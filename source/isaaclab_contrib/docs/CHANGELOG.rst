Changelog
---------

.. towncrier release notes start

8.0.4 (2027-01-01)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :class:`~isaaclab_contrib.sensors.tacsl_sensor.VisuoTactileSensor` placing tactile points incorrectly when the
  elastomer mesh had quad faces, or a translation, rotation or scale relative to the elastomer body.
* Fixed :class:`~isaaclab_contrib.terrains.TrailParallelRampsCfg` drawing a new height for every ramp instead of one height
  for the tallest ramp. Clear cached trail terrains with parallel ramps to regenerate them.


8.0.3 (2026-12-31)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :func:`~isaaclab_contrib.sensors.tacsl_sensor.visuotactile_render.compute_penetration_depth` clipping depths
  before scaling them, so depths beyond the display range now saturate at 1.0.


8.0.2 (2026-12-23)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed the Kit launch arguments (``enable_cameras``, ``multi_gpu``) from the RLinf extension launch.


8.0.1 (2026-12-15)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed :class:`~isaaclab_contrib.sensors.tacsl_sensor.VisuoTactileSensor` to read body states and signed distance
  fields through OVPhysX, so it runs without Isaac Sim. The sensor raises on other physics backends.
  Partial resets refresh contacts and tactile images only for the selected environments.
  The default sampling path avoids a GPU mask readback. The camera clock advances between tactile samples.
  Loading the sensor background uses Pillow. Saving visualizations (``--save_viz``) requires OpenCV.
  The normal channel follows the inward pad axis. On the GelSight R15 this corrects a swap between
  normal and shear forces. Compression is positive.


8.0.0 (2026-12-12)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added procedurally generated mountain-bike trail terrains, :class:`~isaaclab_contrib.terrains.TrailTerrainCfg`,
  with twelve trail features, semantic vertex colors, and the ``TRAIL_TERRAINS_CFG`` generator configuration.

Changed
^^^^^^^

* Changed :class:`~isaaclab_contrib.assets.Multirotor` to build on the OVPhysX articulation of ``isaaclab_ov``
  instead of the Isaac Sim one, so it runs without Kit. The thrust wrench now goes through the instantaneous wrench
  composer, so a wrench set on the permanent wrench composer is applied as well; before, it was ignored.

Removed
^^^^^^^

* Removed the ``Multirotor`` asset, the ``Thruster`` actuator, the Lee geometric controllers, the ``ThrustAction``
  and ``NavigationAction`` terms, and the ``isaaclab_contrib.actuators``, ``isaaclab_contrib.assets``,
  ``isaaclab_contrib.controllers``, ``isaaclab_contrib.mdp`` and ``isaaclab_contrib.utils`` modules.


7.1.1 (2026-12-11)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Changed :class:`~isaaclab_contrib.assets.Multirotor` and
  :class:`~isaaclab_contrib.sensors.VisuoTactileSensor` to take the simulation they belong to as a required
  constructor argument, ``Multirotor(cfg, sim)``.


7.1.0 (2026-12-03)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added split-aware RLinf policy image resizing with matching GR00T metadata and driver-side validation.
* Added configurable terminal-success metrics that preserve completed-episode results across action chunks.

Fixed
^^^^^

* Fixed RLinf environment workers to register the selected Isaac Lab task and discover installed
  external tasks in the simulator subprocess.
* Fixed a device mismatch when RLinf sends CPU action chunks to a GPU Isaac Lab environment
  with hold-on-reset enabled.


7.0.3 (2026-11-17)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added support for environment config overrides in the RLinf generic Isaac Lab environment, read from
  ``init_params.env_overrides``.

Fixed
^^^^^

* Fixed the RLinf extension ignoring ``embodiment_tag_id`` for tags that RLinf already registers. RLinf maps
  ``new_embodiment`` to projector 10, so GR00T N1.5 checkpoints fine-tuned with ``new_embodiment`` = 31 decoded
  actions with the wrong projector. A configured ID now overrides the registered one.
* Fixed multi-GPU RLinf training crashing the renderer at startup. Each env worker now launches Isaac Sim with
  ``multi_gpu=False``, so its renderer only uses the worker's GPU instead of every GPU on the node.


7.0.2 (2026-11-12)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed Lee controller inertia aggregation for bodies with principal axes rotated relative to their link frames.


7.0.1 (2026-11-11)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed :class:`~isaaclab_contrib.actuators.Thruster` and :class:`~isaaclab_contrib.assets.Multirotor` resets to
  take ``env_mask`` and reset the masked environments without synchronizing the device.


7.0.0 (2026-11-10)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* **Breaking:** Removed the unused manual MJWarp/VBD solver, its configuration, and the opt-in
  ``IsaacContrib-Lift-Soft-Franka-Custom-Coupling`` task. Use
  :class:`~isaaclab_newton.physics.coupling.CouplerProxyCfg` and ``Isaac-Lift-Soft-Franka`` with
  ``physics=newton_mjwarp_vbd_proxy`` instead.
* **Breaking:** Removed ``isaaclab_contrib.coupling``. Import the generic coupler and its configurations from
  :mod:`isaaclab_newton.physics.coupling` instead.


6.0.0 (2026-11-07)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Changed :class:`~isaaclab_contrib.coupling.CouplerSolver` and
  :class:`~isaaclab_contrib.custom_coupling.CoupledMJWarpVBDSolver` into solver drivers. The coupler kept each entry's
  driver in ``entries`` and ``build_coupled`` became an instance method; the custom coupled solver kept its sub-solver
  drivers as ``rigid`` and ``soft``.


5.0.1 (2026-10-29)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Viewed packed multirotor defaults as typed components without allocating output buffers or launching a split kernel.


5.0.0 (2026-10-28)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Replaced ``NewtonCouplerManager`` and ``NewtonCoupledMJWarpVBDManager`` with the solvers
  :class:`~isaaclab_contrib.coupling.CouplerSolver` and
  :class:`~isaaclab_contrib.custom_coupling.CoupledMJWarpVBDSolver`, selected by the configurations'
  ``class_type``; each entry's solver is built from its own configuration. Tasks with a custom coupled solver subclass
  :class:`~isaaclab_contrib.coupling.CouplerSolver` and override ``build_coupled``.
* **Breaking:** Renamed ``custom_coupling.coupled_mjwarp_vbd_manager`` and ``custom_coupling.newton_manager_cfg`` to
  ``coupled_mjwarp_vbd_solver`` and ``coupled_mjwarp_vbd_solver_cfg``.
* Added :attr:`~isaaclab_contrib.coupling.CouplerCfg.outer_contact_entry` to collide only one entry's shape pairs in
  the outer collision pipeline. A :class:`~isaaclab_contrib.coupling.CouplerProxyCfg` without proxies now steps its
  entries independently. ``{ENV_REGEX_NS}`` selectors expand against the environment template the manager passes to
  the coupler.
* Changed the coupler to forward :attr:`~isaaclab_newton.physics.NewtonCfg.debug_mode` diagnostics to each entry's
  solver.


4.2.4 (2026-10-27)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the Newton coupler and custom MJWarp--VBD coupling managers to store their solver, collision pipeline and
  contacts on the manager's :class:`~isaaclab_newton.physics.NewtonBackend`.


4.2.3 (2026-10-25)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed coupled solver body and shape selectors to expand ``{ENV_REGEX_NS}`` from the simulation's
  clone template while preserving the original configuration for reuse.


4.2.2 (2026-10-24)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Kept tactile queries explicitly invalidated after initialization and reset so reads
  reflect the current scene state without waiting for another physics step.


4.2.1 (2026-10-23)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed tactile contact-mesh and rigid-body bindings to use clone-plan source paths and destination
  expressions, including custom environment namespaces. Removed the separate contact-component lookup.
* Required exactly one SDF mesh in the tactile contact-object source instead of silently
  choosing the first mesh when several matched.
* Refreshed articulation kinematics before tactile force-field reads so tactile points
  followed root or joint writes before the next physics step.


4.2.0 (2026-10-19)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** The Newton coupler managers are used as instances, like the Newton managers they extend; subclasses
  override their runtime hooks as instance methods.


4.1.0 (2026-10-14)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added fixed and adaptive relaxation settings to
  :class:`~isaaclab_contrib.coupling.CouplerProxyMappingCfg` for stabilizing
  lagged and staggered two-way proxy feedback and expressing one-way coupling
  with zero relaxation from an initial state.


4.0.1 (2026-10-05)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed stale action chunks driving freshly reset environments when
  ``hold_pose_on_midchunk_reset`` was enabled for absolute joint-position policies.


4.0.0 (2026-10-03)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added GR00T N1.7 support through RLinf's native model and processor loader, with configurable
  ``gr00t_mapping.language`` and ``action_mapping.keys`` for observation and action conversion.

Changed
^^^^^^^

* **Breaking:** Updated both GR00T setups to the documented RLinf revision with per-generation model packages
  and action registries. Existing RLinf 0.2 installations must rerun the shared installation step.


3.1.1 (2026-10-01)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed visuo-tactile sensor debug visualization to refresh outdated sensor buffers before drawing.


3.1.0 (2026-09-29)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``CouplerAdmmCfg.contact_max_triangle_pairs`` and
  ``contact_reduction_hashtable_size_factor`` to configure the internal ADMM collision
  buffers independently of the outer Newton collision pipeline, preserving Newton's
  defaults. Validation rejected triangle-pair capacities at or above ``2**20`` with
  ``"latest"`` or ``"sticky"`` matching and explicit overrides unsupported by Newton.


3.0.0 (2026-09-28)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Avoided scalar uploads and CUDA synchronization when resetting selected thrust-action commands.
* Changed the RLinf Isaac Lab environment factory to start the simulation runtime through
  :func:`~isaaclab.app.launch_simulation`, so kitless tasks no longer start Isaac Sim / Kit.

Removed
^^^^^^^

* **Breaking:** Removed ``isaaclab_contrib.deformable`` after moving the implementation to Newton.
  Import ``DeformableObject`` and ``DeformableObjectData`` from :mod:`isaaclab_newton.assets` instead,
  or use the backend-independent :class:`isaaclab.assets.DeformableObject`.

Fixed
^^^^^

* Prepared coupled Newton builders once per selected solver manager, avoiding unnecessary or repeated VBD coloring.


2.0.3 (2026-09-27)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Migrated deformable storage to the shared ``TimestampedBuffer`` container and removed redundant
  zero initialization from fully overwritten read caches.

Fixed
^^^^^

* Accepted environment slices in :meth:`~isaaclab_contrib.assets.Multirotor.reset` and sized thruster
  parameter resampling from the selected slice, so partial slice resets no longer fail.
* Applied Newton's deferred capture lifecycle to coupled solvers and kept fixed MPM entries with
  an unbounded active-cell partition eager. Set the entry's ``max_active_cell_count`` to a positive
  capacity to enable capture for fixed grids.


2.0.2 (2026-09-26)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Published deformable geometry through SDP using clone-plan paths and native particle ranges,
  preserving nonconsecutive environment IDs, custom paths, and position writes between renders.
  Removed the internal Fabric-sync helper; rendering consumers now bind through SDP.


2.0.1 (2026-08-23)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Registered every configured child solver's builder attributes for coupled Newton models.


2.0.0 (2026-08-15)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Moved the standalone VBD solver from
  ``isaaclab_contrib.deformable`` to :mod:`isaaclab_newton.physics`. Import
  :class:`~isaaclab_newton.physics.NewtonVBDManager` and
  :class:`~isaaclab_newton.physics.VBDSolverCfg` from their new location, and
  move ``NewtonModelCfg`` and ``NewtonModelSolverCfg`` soft-contact settings to
  :attr:`~isaaclab_newton.physics.NewtonCfg.soft_contact_cfg`.
* **Breaking:** Removed the
  ``isaaclab_contrib.deformable.CoupledMJWarpVBDSolverCfg`` compatibility
  alias. Import
  :class:`~isaaclab_contrib.custom_coupling.CoupledMJWarpVBDSolverCfg` instead.


1.4.0 (2026-08-14)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Enabled CUDA graph capture for coupled MPM entries that use
  capacity-bounded sparse grids.

Changed
^^^^^^^

* Changed prim path expressions to spell a single path segment ``[^/]`` rather than ``.``, so each
  pattern selects what it selected before now that ``.`` matches ``/`` in
  :func:`~isaaclab.sim.utils.find_matching_prims`.

Fixed
^^^^^

* Fixed single-world coupled MPM reset handling.
* Avoided per-step host synchronization in single-world coupled scenes without
  MPM entries.
* Surfaced asynchronous rebuild failures from nested MPM solvers after CUDA
  graph replay.


1.3.1 (2026-08-13)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated Newton coupler configuration checks to support
  :class:`~isaaclab_newton.physics.KaminoPADMMSolverCfg` and
  :class:`~isaaclab_newton.physics.KaminoDVISolverCfg`.


1.3.0 (2026-08-09)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab_contrib.deformable.VBDSolverCfg.rigid_body_particle_contact_buffer_size`
  to size each body's particle, edge, and face soft-contact list. Contacts past the buffer are
  dropped from the body's reaction list, which can inject energy.


1.2.0 (2026-08-08)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added Newton visualizer rigid-body dragging support to VBD and
  :class:`~isaaclab_contrib.coupling.NewtonCouplerManager`.

Fixed
^^^^^

* Fixed single-world coupled MPM resets by promoting the only local world to a full-grid reset.


1.1.0 (2026-08-04)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added VBD cable support.


1.0.0 (2026-08-01)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the opt-in :mod:`isaaclab_contrib.custom_coupling` example. Import
  :mod:`isaaclab_contrib.custom_coupling.tasks` explicitly to register
  ``IsaacContrib-Lift-Soft-Franka-Custom-Coupling``.

Deprecated
^^^^^^^^^^

* Deprecated :class:`~isaaclab_contrib.deformable.CoupledMJWarpVBDSolverCfg`. Use
  :class:`~isaaclab_contrib.coupling.CouplerProxyCfg` for MJWarp and VBD
  coupling, or :class:`~isaaclab_contrib.custom_coupling.CoupledMJWarpVBDSolverCfg`
  to stay on the manual coupler.

Removed
^^^^^^^

* **Breaking:** Moved ``NewtonCoupledMJWarpVBDManager`` and its reaction kernel out
  of :mod:`isaaclab_contrib.deformable` and into the opt-in
  :mod:`isaaclab_contrib.custom_coupling` example, and removed the
  ``isaaclab_contrib.deformable.coupled_mjwarp_vbd_manager`` module. Import the
  manager from :mod:`isaaclab_contrib.custom_coupling.coupled_mjwarp_vbd_manager`
  instead. Configurations that reference the manager through
  :class:`~isaaclab_contrib.deformable.CoupledMJWarpVBDSolverCfg` keep working and
  now resolve to the moved class.

* **Breaking:** Removed ``CoupledFeatherstoneVBDSolverCfg`` and
  ``NewtonCoupledFeatherstoneVBDManager`` from
  :mod:`isaaclab_contrib.deformable`. Switch the rigid solver to MJWarp and use
  :class:`~isaaclab_contrib.coupling.CouplerProxyCfg` or the opt-in
  :mod:`isaaclab_contrib.custom_coupling` example.


0.5.2 (2026-07-29)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the Lee controller base to read body masses and inertias from the
  public-order :attr:`~isaaclab.assets.ArticulationData.body_mass` and
  :attr:`~isaaclab.assets.ArticulationData.body_inertia` buffers instead of the
  backend-order tensor view, so per-body terms pair correctly with the
  public-order center-of-mass buffers under a non-identity
  :attr:`~isaaclab.assets.ArticulationCfg.body_ordering`.


0.5.1 (2026-07-26)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the type-only import of ``ModelView`` in
  :class:`~isaaclab_contrib.coupling.CouplerEntryCfg`, which Newton moved from ``newton`` to
  ``newton.solvers.experimental.coupled``.


0.5.0 (2026-07-24)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :mod:`isaaclab_contrib.coupling`, exposing
  :class:`~isaaclab_contrib.coupling.coupler.NewtonCouplerManager`
  together with the
  :class:`~isaaclab_contrib.coupling.coupler_cfg.CouplerCfg`
  base config and two algorithm-specific subclasses:
  :class:`~isaaclab_contrib.coupling.coupler_cfg.CouplerProxyCfg`
  (wrapping :class:`newton.solvers.experimental.coupled.SolverCoupledProxy`) and
  :class:`~isaaclab_contrib.coupling.coupler_cfg.CouplerAdmmCfg`
  (wrapping :class:`newton.solvers.experimental.coupled.SolverCoupledADMM`).
  The coupler partitions the Newton model among explicit, named
  :class:`~isaaclab_contrib.coupling.coupler_cfg.CouplerEntryCfg`
  entries, instantiates each sub-solver from its config, and connects entries
  through named proxy mappings or symmetric ADMM contact pairs.

* Added support for prim-path regex strings (e.g.
  ``"/World/envs/env_.*/MyCube"``) in the body-selector lists of
  :class:`~isaaclab_contrib.coupling.coupler_cfg.CouplerEntryCfg`
  and :class:`~isaaclab_contrib.coupling.coupler_cfg.CouplerProxyMappingCfg`.
  Raw Newton body ids may also be given directly as integers in
  :attr:`~isaaclab_contrib.coupling.coupler_cfg.CouplerProxyMappingCfg.bodies`.

* Added :class:`~isaaclab_contrib.deformable.newton_manager_cfg.NewtonModelSolverCfg`,
  a shared solver-config base whose ``model_cfg``
  (:class:`~isaaclab_contrib.deformable.newton_manager_cfg.NewtonModelCfg`) is
  applied to the finalized Newton model. The VBD and coupler configs inherit it.

* Added implicit MPM support for coupled-solver entries, including per-entry
  substeps and in-place stepping.

Changed
^^^^^^^

* **Breaking:** Removed ``ISAACLAB_CONTRIB_METADATA`` and ``ISAACLAB_CONTRIB_EXT_DIR`` from
  :mod:`isaaclab_contrib`. These constants were populated from the now-deleted
  ``config/extension.toml`` Kit extension manifest.
* Removed the model-global ``shape_material_ke/kd/mu`` fields from
  :class:`~isaaclab_contrib.deformable.newton_manager_cfg.NewtonModelCfg`, which
  filled every rigid shape's material and clobbered per-asset materials. Set
  per-shape defaults through
  :class:`~isaaclab_newton.physics.NewtonShapeCfg` on ``NewtonCfg.default_shape_cfg``
  instead; per-asset materials now override those defaults. The model-global
  ``soft_contact_ke/kd/mu`` fields are unchanged.
* Changed :class:`~isaaclab_contrib.deformable.DeformableObject` to follow the backend's
  default physics context (``isaaclab_newton.cloner.PHYSICS_CONTEXT``) directed by the asset
  cfg: USD clones now accompany Newton replication only under Kit, instead of unconditionally,
  matching the other Newton assets.

Removed
^^^^^^^

* Removed ``config/extension.toml`` Kit extension manifest. Inter-package dependencies are now
  declared via PEP 508 ``file:`` references in ``[project.dependencies]`` of ``pyproject.toml``.

Fixed
^^^^^

* Fixed proxy-coupled source solvers configured for external contacts to receive
  contacts from Newton's shared collision pipeline. Proxy destinations continue
  to use their entry-local collision pipeline.
* Fixed :class:`~isaaclab_contrib.coupling.CouplerCfg` to reject inactive
  entries and unsupported nested solver configurations.

* Fixed proxy collision fallback and MPM contact and graph-capture policy.


0.4.7 (2026-07-13)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed simulation mesh discovery in :class:`~isaaclab_contrib.deformable.DeformableObject` to detect
  deformable sim API schemas authored as unregistered tokens (e.g. by Newton), so surface deformables
  no longer fall back to treating the visual mesh as the simulation mesh.


0.4.6 (2026-07-01)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed two-way rigid-deformable contact reactions with Newton shape margins.


0.4.5 (2026-06-08)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed Newton deformable clone replication and Fabric particle sync setup.


0.4.4 (2026-06-06)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed RLinf optional dependency installation on DGX Spark and aarch64 by
  replacing ``decord`` with ``decord2`` in the ``rlinf`` extras.


0.4.3 (2026-06-05)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed deformable Newton test presets to rely on iterative MuJoCo Warp line search.


0.4.2 (2026-06-04)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated the TacSL visuotactile sensor demo, documentation, and tests to use
  current PhysX configuration and wrench APIs.


0.4.1 (2026-06-02)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``--rl_model_path`` CLI flag to ``play.py`` for evaluating RL-finetuned checkpoints.
  The base model architecture is loaded via ``--model_path`` and the RL-trained weights
  (``full_weights.pt``) are overlaid from the checkpoint directory.

Fixed
^^^^^

* Fixed Newton replicated-scene setup for deformable VBD managers to use
  clone-plan source prims.


0.4.0 (2026-05-20)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :mod:`isaaclab_contrib.deformable` with contributed Newton deformable
  asset and VBD solver support, including
  :class:`~isaaclab_contrib.deformable.DeformableObject`,
  :class:`~isaaclab_contrib.deformable.VBDSolverCfg`,
  :class:`~isaaclab_contrib.deformable.CoupledMJWarpVBDSolverCfg`, and
  :class:`~isaaclab_contrib.deformable.CoupledFeatherstoneVBDSolverCfg` for
  one- and two-way rigid-deformable coupling.
* Added :class:`~isaaclab_contrib.deformable.NewtonModelCfg` for shared Newton
  deformable contact parameters.
* Added Newton deformable coupling documentation with Franka soft-body lift
  tuning guidance for
  :class:`~isaaclab_contrib.deformable.CoupledMJWarpVBDSolverCfg` and
  :class:`~isaaclab_contrib.deformable.NewtonModelCfg`.

Fixed
^^^^^

* Fixed ``[rlinf]`` extra dependency declarations to avoid version conflicts with IsaacLab core
  (torch, transformers, tokenizers). Conflicting packages are now documented as manual ``--no-deps``
  installation steps.


0.3.2 (2026-05-12)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Removed ``_patched_reset`` monkey-patch in RLinf extension; use
  ``num_rerenders_on_reset`` env config instead.


0.3.1 (2026-05-09)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated TacSL visuotactile sensor camera configuration and examples to use
  :class:`~isaaclab.sensors.CameraCfg` and :class:`~isaaclab.sensors.Camera`
  instead of deprecated tiled-camera aliases.


0.3.0 (2026-02-13)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated multirotor asset and TacSL visuotactile sensor to wrap warp data
  property accesses with ``wp.to_torch()``.


0.2.1 (2026-02-03)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated the multirotor asset to use the new base classes from the isaaclab_physx package.


0.2.0 (2026-01-30)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated the multirotor asset to use the new base classes from the isaaclab_physx package.


0.1.0 (2026-01-30)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^


* Changed the quaternion ordering to match warp, PhysX, and Newton native XYZW quaternion ordering.


0.0.2 (2026-01-28)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :mod:`isaaclab_contrib.sensors.tacsl_sensor` module with the TacSL tactile sensor implementation
  from :cite:t:`si2022taxim`.


0.0.1 (2025-12-17)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added initial implementation for multi rotor systems.
