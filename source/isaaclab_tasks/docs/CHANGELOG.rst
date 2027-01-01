Changelog
---------

.. towncrier release notes start

43.0.2 (2027-01-01)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed normalized AutoMate SoftDTW for unequal sequence lengths and broadcastable batches.
  Padded trajectories now support normalization and gradients through the same batched computation.


43.0.1 (2026-12-31)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the yaw action of ``IsaacContrib-Factory-NutThread-Direct``. The mapping to the one-sided rotation range was
  written back into the action buffer on every physics step, so the commanded rotation hardly depended on the policy.
  Policies trained with the previous behavior should be retrained.
* Fixed :func:`~isaaclab_tasks.utils.parse_cfg.get_checkpoint_path` failing for a relative ``log_path``, which it
  repeated in the run directory path.
* Aligned Factory and AutoMate velocities and Jacobians with the controlled fingertip link.
* Kept FORGE force observations in the sensor joint axes and reset smoothing only for the selected environments.


43.0.0 (2026-12-30)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Shared preset resolution between task listing and the environment browser so each distinct selection
  is validated once while the browser retains all valid command-line choices.
* **Breaking:** ``Isaac-Motion-Tracking-G1`` now uses :obj:`~isaaclab_assets.robots.unitree.G1_CFG`. Motor gains are
  unchanged. Replace actuator overrides for ``legs``, ``feet``, ``waist``, ``waist_yaw`` and ``arms`` with the corresponding
  motor groups. For example, hip roll and knee joints now use ``7520_22``, while hip pitch and yaw use ``7520_14``.
* Changed the G1 locomanipulation tasks to use :obj:`~isaaclab_assets.robots.unitree.G1_HIGH_PD_CFG`, the new name of
  ``G1_29DOF_CFG``. The robot settings are unchanged.


42.0.0 (2026-12-29)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Deprecated ``visualizer=none``. Omit the visualizer selector to run headlessly.

Fixed
^^^^^

* Accelerated :func:`~isaaclab_tasks.utils.hydra.resolve_task_runs` by loading the task once and
  materializing the active branches once per distinct selection for configs without interpolations.


41.0.0 (2026-12-24)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Shared config field traversal with validation and the launcher. Preset discovery preserves distinct paths
  to shared objects and stops at references back to their ancestors.

Removed
^^^^^^^

* **Breaking:** Removed the unused ``use_fabric`` argument from ``parse_env_cfg()``. Pass overrides by keyword.

Fixed
^^^^^

* Fixed :class:`~isaaclab_tasks.core.lift.mdp.commands.pose_commands.ObjectUniformPoseCommand` initializing its pose command buffers with an XYZW 180-degree X rotation instead of the identity quaternion.
* Fixed ``Isaac-Fourbar-Pole-Swingup`` resets keeping the previous episode's body velocities in environments far from the
  world origin, where the Kamino forward-kinematics solve did not converge.


40.0.0 (2026-12-23)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-IK-Rel-Abs-Gripper``
  for relative wrist commands and absolute finger positions on OVPhysX.

Changed
^^^^^^^

* Moved ``GalbotLeftArmJointPositionCubeStackVisuomotorEnvCfg`` from ``stack_rmp_rel_env_cfg``
  to ``stack_visuomotor_env_cfg``. The old import still works with a deprecation warning.
* **Breaking:** Unset ``USE_RELATIVE_MODE`` for joint-position policies. XR wrist poses are not
  joint targets. For keyboard or SpaceMouse control, use
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-IK-Rel``.
* **Breaking:** G1 InspireFTP now runs on OVPhysX at 240 Hz with 12 physics steps per command,
  preserving the 20 Hz control rate. Update physics-step callbacks that assumed 120 Hz.
  Pink IK loads the packaged ``G1_inspire_kinematics.urdf`` for hand kinematics.

Removed
^^^^^^^

* **Breaking:** Removed ``IsaacContrib-Place-Toy2Box-Agibot-Right-Arm-RmpFlow``,
  ``IsaacContrib-Place-Mug-Agibot-Left-Arm-RmpFlow``, ``IsaacContrib-Stack-Cube-Galbot-Right-Arm-Suction-RmpFlow``,
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-RmpFlow``,
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor`` and
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-RmpFlow``.
  Use the matching ``-IK-Rel`` tasks for new commands. Keep Isaac Lab 3.1 for RMPflow recordings.
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-Joint-Position`` stays.
* **Breaking:** Removed ``SURFACE_GRIPPER_PHYSX_CFG``, the ``raise_if_surface_gripper_on_newton`` and ``raise_if_surface_gripper_on_gpu``
  helpers, and the ``randomize_visual_texture_material`` stack event.


39.0.0 (2026-12-19)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Changed the contact sensors of the velocity tasks (ANYmal-B/C/D, A1, Asimov-1, Cassie, Digit, G1, Go2,
  H1, H2, MicroDuck and Spot) and of the G1 and MicroDuck motion-tracking tasks to sense only the robot bodies with
  colliders. The other bodies never reported a contact. Terms that read sensor bodies by name are unchanged; code that
  indexes these sensors' buffers by position must look the bodies up by name with
  :meth:`~isaaclab.sensors.ContactSensor.find_sensors`. The G1 motion-tracking self-collision force matrix also drops
  the filter columns of the bodies without colliders, which were always zero.
* **Breaking:** Removed ANYmal-D's ``undesired_contacts`` reward, and with it the ``Episode_Reward/undesired_contacts``
  log entry, and Digit's rods from its ``undesired_contacts`` reward, which keeps penalizing the tarsus. The minimal
  colliders of ANYmal-D leave its thighs without colliders, and Digit's rods have none, so these terms were always
  zero.
* Removed the explicit ``bilateral_solver_type="LLTBRCM"`` from the Kamino presets of the Ant, Cartpole, Four-bar Pole,
  DR Legs and velocity tasks, since LLTBRCM is now the Kamino SCC default.
* Changed the Kamino preset of ``Isaac-Pendulum-MARL-Direct`` from LLTB to LLTBRCM, the new Kamino SCC default.
* Switched the H2 Sharpa apple pick-and-place and AGX Orin packing tasks to OVPhysX and
  their three fisheye cameras to OVRTX. The front and wrist cameras follow their
  mounting links throughout each rollout. Both tasks render the room scan as native
  USD Gaussians so the background appears in every environment.

Removed
^^^^^^^

* Removed the bundled Sharpa RJ45 and Rizon–Sharpa coffee demos pending an updated demo repository.
  Pin a source checkout to a revision that includes them to reproduce earlier runs.

Fixed
^^^^^

* Fixed the H2 Sharpa Pack AGX box floor and seating check so a device resting on the
  table below the box no longer counts as packed.


38.0.0 (2026-12-18)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``IsaacContrib-Place-Mug-Agibot-Left-Arm-IK-Rel`` for upright mug placement with left-arm relative differential IK on OVPhysX.
* Added ``IsaacContrib-Place-Toy2Box-Agibot-Right-Arm-IK-Rel`` for relative differential IK control of the AgiBot right arm on OVPhysX.

Changed
^^^^^^^

* **Breaking:** Moved the AgiBot mug scene, observation, event and termination configurations from
  ``place_upright_mug_rmp_rel_env_cfg`` to ``place_upright_mug_env_cfg``. Import ``ActionsCfg`` from
  ``place_toy2box_env_cfg``.
* **Breaking:** Moved the shared AgiBot toy placement scene configs from ``place_toy2box_rmp_rel_env_cfg``
  to ``place_toy2box_env_cfg``. Import them from the new module.
* Updated task visualization calls to use ``SimulationContext.step_visualization()``.
* Changed the cartpole, ANYmal, G1 and MicroDuck symmetry augmentation to reflections compiled from the data patterns
  of their terms, declared in their agents' :class:`~isaaclab_rl.rsl_rl.RslRlSymmetryCfg`. The environments are
  unchanged. The velocity agents share the term patterns and per-robot mirror-name rules in
  :mod:`isaaclab_tasks.core.velocity.config.symmetry_cfg`. The G1 depth student's mirror distillation has its own
  algorithm configuration, which requires the reflection of its paired depth cameras for the RSL-RL runner to compile.
* Changed the ``physx`` preset name to select a preset's ``ovphysx`` field when the preset declares no ``physx`` field,
  so :class:`~isaaclab_tasks.utils.hydra.PresetCfg` subclasses declare only ``ovphysx`` instead of a
  ``physx = ovphysx`` alias. Selecting ``physx`` emits no warning.

Removed
^^^^^^^

* **Breaking:** Removed ``compute_symmetric_states`` from ``isaaclab_tasks.core.cartpole.mdp.symmetry``,
  ``isaaclab_tasks.core.velocity.mdp.symmetry.anymal``, ``isaaclab_tasks.core.velocity.mdp.symmetry.g1`` and
  ``isaaclab_tasks.contrib.microduck.mdp.symmetry``. Use ``CARTPOLE_SYMMETRY_CFG``, ``ANYMAL_SYMMETRY_CFG``,
  ``G1_SYMMETRY_CFG`` or ``MICRODUCK_SYMMETRY_CFG`` as the agent's symmetry configuration instead.

Fixed
^^^^^

* Fixed the AgiBot mug grasp signal for RMPFlow and Mimic by monitoring both left finger pads instead of the right hand.
* Fixed the left/right symmetry augmentation of the velocity G1 elbow roll joints, which kept their sign instead of
  negating it like the other roll joints.
* Fixed the G1 terrain and DR Legs tasks rejecting ``presets=ovphysx``. Their OvPhysX presets were declared only
  under the ``physx`` name.
* Fixed placement checks to use the current pose of a movable G1 destination table.
* Cleared the previous G1 locomotion policy outputs when resetting an episode.


37.1.2 (2026-12-17)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the Franka Pour task and the Rizon-Sharpa coffee demo to declare which colliders touch the MPM media with
  scene :attr:`~isaaclab.scene.InteractiveSceneCfg.collision_filter` groups, and to author their MPM margins and
  friction with :class:`~isaaclab_newton.sim.schemas.MPMCollisionCfg` on the scene spawns, instead of rewriting shape
  flags, margins and friction in Newton builder hooks.
* Added ``CoffeeDemoEnvCfg.container_margin_voxels`` for the coffee demo's container margin, which was fixed at
  0.3 voxels.

Fixed
^^^^^

* Fixed Isaac Sim 6.3 SimReady object, sky, and material paths used by manipulation tasks,
  and replaced an unavailable air-filter prop with a single-body beverage can within the existing
  size and mass limits.
* Fixed ``IsaacContrib-Keyboard-SO101`` so ``presets=ovphysx`` selects the same OvPhysX solver,
  partitioned keyboard, and robot USD variant as ``presets=physx``.


37.1.1 (2026-12-16)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the lights of ``IsaacContrib-TableTop-PickPlace-Franka`` to RTX-scale intensities, which Newton cameras
  now expose like RTX, so its images stay as before.
* **Breaking:** ``IsaacContrib-Stack-Cube-UR10-Long-Suction-IK-Rel`` and
  ``IsaacContrib-Stack-Cube-UR10-Short-Suction-IK-Rel`` now require Newton and run on the default device.
  The tasks use 4.7 cm boxes to avoid tilted block colliders. To resize the cubes, set
  ``scene.cube_1.spawn.size`` and the equivalent fields for cubes 2 and 3. The ``cube_scale`` field was removed.

Fixed
^^^^^

* Fixed ``Isaac-Lift-Soft-Franka`` and ``Isaac-Lift-Cloth-Franka`` diverging to NaN mid-grasp, which crashed the
  soft-lift state machine and was silent in multi-environment runs. The passive mimic finger was undamped and capped
  at 1 N, so it rang against the soft-body contact feedback; it now has damping and the asset's default effort limit.
* Fixed the packing table missing from the Newton visualizer in the GR1T2 pick-place and G1 pick-place tasks on
  OVPhysX and Newton. The table's meshes stay visual-only, and guide-purpose copies of them carry the collision,
  because the Newton visualizer hides colliders on bodies that also have visual geometry.
* Fixed the missing Rizon Sharpa bundle error to explain how to use the public asset or a local bundle.
* Fixed the SO-101 leader-arm task ``IsaacContrib-Stack-Cube-SO101-Joint-Teleop-v0`` keeping the follower's gripper
  closed for half of the leader's travel and never opening it fully. The leader is now calibrated with its gripper
  fully closed, and the task maps that zero onto the follower's -10 deg closed stop. Recalibrate a leader whose
  calibration was taken with the gripper at mid travel.


37.1.0 (2026-12-15)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-IK-Rel`` and
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-IK-Rel`` tasks. They drive the Galbot left arm with
  relative end-effector pose commands through differential IK, so they run without Isaac Sim, unlike the RMPflow
  variants. Both IK tasks keep commanded arm positions within Galbot's soft joint limits.
* Added ``IsaacContrib-Stack-Cube-Galbot-Right-Arm-Suction-IK-Rel``, a Newton differential-IK variant of the
  Galbot right-arm suction cube-stacking task that uses the Newton surface gripper and runs without Isaac Sim.

Fixed
^^^^^

* Enabled PhysX scene queries for Galbot and UR10 suction stacking tasks so cups can attach without the Kit GUI.


37.0.0 (2026-12-12)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Added torso-contact termination above 1 N and pelvis clearance termination below 0.4 m above terrain to the Asimov-1 velocity task while retaining its orientation and timeout conditions.
* Excluded head–torso collisions through the scene collision filter without modifying the Asimov-1 SimReady asset.
* Removed the explicit ``integrator="euler"`` from the Kamino presets of the Ant, Cartpole, Four-bar Pole and DR Legs
  tasks, since Euler is now the Kamino default.
* Changed the PhysX physics of the G1 Terrain, Keyboard SO101, Drone ARL, and NutPour and ExhaustPipe GR1T2 Pink IK
  tasks from Isaac Sim PhysX to :class:`~isaaclab_ov.physics.OvPhysxCfg`, so they run without Kit. The two Pink IK
  tasks load the committed GR1T2 kinematics URDF instead of converting the robot USD with Isaac Sim at startup.
* Changed the Humanoid AMP tasks to :class:`~isaaclab_ov.physics.OvPhysxCfg`. The motion files are matched to the
  robot through the ``mjcf:<axis>:name`` joint attributes, because OVPhysX names multi-axis joint DOFs
  ``<joint>:<n>``.
* Changed the PhysX physics of the DrLegs Hold Pose and Walk tasks to :class:`~isaaclab_ov.physics.OvPhysxCfg`.
  OVPhysX ignores the asset's legacy PhysX joint friction, so the tasks run without it until calibrated actuator
  friction values exist.

Removed
^^^^^^^

* Removed the PhysX particle variant of the G1 Terrain granular course, which needed Kit. The course runs on
  Newton MPM and raises a :class:`ValueError` when :class:`~isaaclab_ov.physics.OvPhysxCfg` is selected.
* Removed the Drone ARL tasks ``IsaacContrib-Navigation-3DObstacles-ARL-Robot-1`` and
  ``IsaacContrib-TrackPositionNoObstacles-ARL-Robot-1``.

Fixed
^^^^^

* Fixed the object-in-focus bookkeeping of the instance-randomized cube-stack task.
  :class:`~isaaclab_tasks.contrib.stack.mdp.stack_events.randomize_rigid_objects_in_focus` rebuilt
  ``env.rigid_objects_in_focus`` from the reset environments only, so a partial reset dropped the
  selections of the other environments and the instance-randomize observations raised an
  ``IndexError`` or read another environment's cubes. The event is now a class term that creates
  ``env.rigid_objects_in_focus`` as a ``(num_envs, num_collections)`` tensor before the observation manager
  sizes its terms, so ``object`` and ``cube_orientations`` are no longer sized as 9 values instead of 39 and 12.


36.0.0 (2026-12-11)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added MicroDuck whole-body motion tracking with native BAM actuators
  and in-memory source body-name and link-origin velocity adaptation without
  modifying reference files or the shared motion loader.
* Added a unified MicroDuck foot-and-head-tracking task with independent foot and head
  height-error limits, reusing the shared tracking observations and PPO configuration.
* Added optional body selection and per-body averaging to the shared position-tracking
  reward while preserving its whole-body defaults.
* Added the default Shuffle reference, Command Builder entry, and MicroDuck motion-tracking guide.

Changed
^^^^^^^

* Changed the humanoid AMP ``MotionLoader`` to return body rotations in ``(x, y, z, w)`` order, converting the
  motion file's ``(w, x, y, z)`` rotations once at load.
* Replaced hand-written quaternion SLERP in the humanoid AMP motion loader, the Rizon coffee scripted policy, and the
  G1 Newton wrist-target ramp with :func:`~isaaclab.utils.math.quat_slerp`.
* Switched the ``newton_kamino`` presets for Cartpole, Ant, the multi-agent pendulum,
  Fourbar Pole, and DR Legs to split constraint coupling (SCC). Fourbar Pole and
  DR Legs also use SCC when no physics preset is specified. Revalidate policies
  trained with P-ADMM; use the original Isaac Lab and Newton revisions for exact
  reproduction.
* Tuned the Cartpole and Fourbar Pole SCC presets for faster stepping with a
  dense Jacobian and the ``LLTBRCM`` bilateral solver.
* Restored the 3.1 N·m driven-joint effort limit for DR Legs on Kamino. Policies
  trained with uncapped effort should be re-evaluated with the restored limit.
* Changed the Rizon Sharpa coffee renderer to build its grains and water stage in metres with
  :func:`~isaaclab.sim.utils.stage.create_new_stage`.
* Changed the Allegro, Kuka-Allegro, Shadow Hand, Factory and AutoMate tasks to take their OVPhysX joint friction from
  their robots' actuator configurations, as on Newton. ``KukaAllegroPhysicsCfg`` is removed; the Kuka-Allegro tasks use
  the lift physics presets.
* Removed the ignored ``collision_group`` settings from task scenes.

Removed
^^^^^^^

* Removed the ``kit`` entry of :class:`~isaaclab_tasks.utils.presets.MultiBackendVisualizerCfg`, so the
  ``visualizer=kit`` preset is gone.
* Removed the Kit views of the contrib tasks: ``CoffeeKitBackendCfg`` and the Kit publication of the coffee demo,
  and the Kit spectator camera of the G1 terrain task; ``prepare_view`` no longer takes a Kit visualizer.

Fixed
^^^^^

* Fixed the humanoid AMP ``MotionLoader`` sampling between frames. It rounded
  the frame position to the nearest frame, so for the second half of every frame interval it extrapolated with a
  negative blend instead of interpolating from the previous frame. Times outside the motion now return its first
  or last frame.
* Fixed :class:`~isaaclab_tasks.contrib.deploy.mdp.ResetSampledConstantNoiseModel` sampling one scalar per
  environment and copying it to every component, so the gear assembly ``gear_shaft_pos`` noise only moved the shaft
  along the ``(1, 1, 1)`` diagonal. It now reuses :class:`~isaaclab.utils.noise.NoiseModelWithAdditiveBias`, so each
  component gets its own noise, per-component tensor ranges no longer raise a shape error on reset, and ``reset``
  accepts ``env_mask``. Its configuration now rejects non-``"add"`` operations, which were previously incorrect.


35.0.0 (2026-12-10)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Moved the Galbot right-arm suction stack configurations to ``stack_right_arm_suction_env_cfg`` so the left-arm modules do not import :mod:`isaaclab_isaacsim`.
* Stopped importing :mod:`isaaclab_isaacsim` in the contrib Stack, Lift and humanoid teleoperation tasks that
  run on OVPhysX or Newton. The surface-gripper tasks keep Isaac Sim PhysX.
* Moved the GR1T2 Fourier hand and Unitree Inspire hand dex-retargeting configurations next to their
  pick-and-place tasks, since the Kit XR retargeters that held them were removed. They are now
  included in the package data.
* Removed the DLSS settings from the XR camera feeds of the GR1T2 and G1 pick-and-place tasks. Only the
  removed Kit camera-feed presenter applied them.
* Removed the ``placement`` setting from the XR camera feed layouts of the G1 pick-and-place tasks, since the
  field was removed; OVXR shows the panels head-locked as before.
* Moved the heterogeneous tabletop task's two serving trays to their published Isaac Sim 6.3 SimReady paths.

Removed
^^^^^^^

* **Breaking:** Removed the duplicate ``create_primitive_mesh`` functions in the lift and NIST task utilities.
  Use :func:`isaaclab.utils.mesh.create_trimesh_from_geom_shape` instead.

Fixed
^^^^^

* Fixed the depth camera of the ``IsaacContrib-Navigation-3DObstacles-ARL-Robot-1`` task being mounted upside down.
  Its offset rotation was the identity quaternion in the former ``(w, x, y, z)`` order, which in the current
  ``(x, y, z, w)`` order is a 180 degree rotation about the x-axis. Policy checkpoints trained with the old
  offset may need retraining because their depth images were rotated.
* Fixed the GB300 Sharpa insertion hydroelastic contact setup, which failed with a ``TypeError`` because it
  set the ``margin_contact_area`` option that Newton removed.
* Fixed the Galbot right-arm suction RmpFlow stack task not enabling CCD in its Isaac Sim PhysX configuration.
* Fixed lift and NIST point clouds and collision meshes ignoring primitive axes or shifting rotated cones.
  Lift sampling caches now distinguish shape topology as well as dimensions and relative transforms.
* Fixed the cabinet frame orientations of the heterogeneous multitask manipulation task. ``offset_body_pose``
  converted its ``(x, y, z, w)`` offset rotation to ``(w, x, y, z)`` before composing it in ``(x, y, z, w)``,
  so the identity TCP offset became a 180 degree rotation about the x-axis and ``cabinet_align_ee_handle``
  paid 0 instead of 1 for a correctly aligned grasp. Policy checkpoints trained with the old reward may need
  retraining.
* Fixed the assemble trocar Newton collider conversion skipping meshes inside instances nested below a
  collider Xform. Those colliders were removed without moving their collision API onto the meshes.
* Publish Sharpa Coffee render geometry through the installed OVStage USD API
  when the renderer uses an independent OVStage.
* Fixed startup of ``IsaacContrib-UR10-Particle-Push`` with multiple environments by
  resolving reset poses in the authored environment frame.


34.1.0 (2026-12-09)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added reset-label by assembly-variant heatmaps of the success rate and sampling probability to the NIST
  ``variant_reset_accumulator`` term, published to RSL-RL's image logging every ``image_interval`` steps.

Changed
^^^^^^^

* Read OVRTX scene ownership from the native backend configuration when rendering coffee geometry.
* Updated the heterogeneous tabletop task to use the relocated Isaac Sim 6.3 SimReady assets.
  Kept the two serving trays on their available 6.2 URLs.

Fixed
^^^^^

* Fixed wrist-camera initialization in the Franka visuomotor stacking tasks on Newton while retaining hierarchy-independent camera path expressions.
* Fixed type checkers rejecting :class:`~isaaclab_tasks.utils.PresetCfg` instances, such as a physics preset passed as
  ``SimulationCfg(physics=...)``: they now take a preset for the config that it resolves to.


34.0.0 (2026-12-08)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the task configurations to import PhysX schema and material configurations from :mod:`isaaclab_ov`.
* Set Isaac Sim PhysX explicitly on the GR1T2 exhaust pipe and nut pouring tasks, which relied on the
  previous default physics.
* Changed the ``physx`` physics preset to always select the task's :class:`~isaaclab_ov.physics.OvPhysxCfg` when the
  task has one. It selected Isaac Sim PhysX when Kit was running. The DR legs, G1 terrain, SO101 keyboard, NIST and
  surface-gripper stack tasks have no OvPhysX configuration and keep Isaac Sim PhysX under ``physx``.

Removed
^^^^^^^

* Removed the ``isaacsim_physx`` physics preset from every task. Use ``physx`` or ``ovphysx``.

Fixed
^^^^^

* Fixed the dual-Franka shoelace task installing both laces displaced by the first environment's origin when the
  stage is not replicated (Kit-less Newton runs with more than one environment): the settled lace poses are now
  read in the frame of the source environment prim.
* Fixed :func:`~isaaclab_tasks.contrib.teleop_physics_cfg.prepare_humanoid_teleop_environment` failing on a
  configuration whose ``sim.physics`` is unset. It now prepares the default Newton physics.


33.0.1 (2026-12-06)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed FORGE policy linear and angular velocity observations to use consecutive noisy poses
  without overwriting Factory's true-pose history, and corrected the XYZW
  quaternion projection to retain yaw motion with unit rotations. Existing policy checkpoints may need retraining
  because the velocity inputs changed.


33.0.0 (2026-12-05)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added tracking cameras to the core tasks: a fixed view of the environment, or a view that follows the robot for
  locomotion tasks. Record them with ``--video viz:newton_gl:tracking``.

Changed
^^^^^^^

* Changed the ``rtx`` renderer preset to always select :class:`~isaaclab_ov.renderers.OVRTXRendererCfg`. It
  selected the Isaac RTX renderer when Kit was running.
* Changed the G1 locomanipulation XR head panels to stop isolating the camera from SceneUI, since that required the
  removed Isaac RTX camera renderer.

Removed
^^^^^^^

* Removed the ``isaacsim_rtx`` renderer preset, its ``isaacsim_rtx_renderer`` alias and
  ``isaaclab_tasks.utils.presets.set_isaac_rtx_global_settings``.

Fixed
^^^^^

* Fixed the Asimov ``JointZeroOffsetPositionAction`` to keep its calibration zero offset when the default joint
  offset reloads on reset.


32.0.1 (2026-12-04)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the default reference for ``Isaac-Motion-Tracking-G1`` to ``jump_and_turn`` to match the pretrained
  example. Set ``env.commands.motion.motion_file`` to ``g1_spinkick.npz`` under the motion asset
  directory to continue training or playing spin-kick policies.
* Updated the default motion filename to ``g1_jump_and_turn.npz``.


32.0.0 (2026-12-03)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the ``IsaacContrib-Cartpole-Camera-Fovi`` task in :mod:`isaaclab_tasks.contrib.active_gaze`: the Cartpole
  camera task with a foveated camera whose gaze the policy moves, trained with gaze-supervised PPO and a fixed gaze
  action noise. It is registered when the ``fovi`` extra is installed.
* Added the ``newton_optix`` renderer preset to the render benchmark camera.
* Added ``IsaacContrib-TableTop-PickPlace-Franka``: a shared tabletop scene for vision-language-action policies
  on Newton, with bounded combinations from a tagged object catalog instead of fixed per-benchmark layouts.
  Sampling chooses categories uniformly before assets uniformly within each category, without enumerating combinations.
  Every slot offers the complete catalog and a non-colliding placeholder. Every reset resamples the object count,
  category composition and concrete assets, including a size-compatible pair for an evaluable task. Slot roles
  are interchangeable, and any environment can request any globally indexed task family.
  Geometry uses SAH BVHs to keep dense reset-time mesh-overlap queries stable.
  Reset places objects collision-free inside the polygon intersection of the declared, measured tabletop outline and a
  hand-defined robot workspace, preserving outlines and holes. Batched footprint/boundary checks use
  tensor operations without a task dependency on Shapely. Placement samples COM poses using
  collision geometry relative to the simulator COM, accounting for mesh and COM offsets from the asset origin.
  Nine explicit NVIDIA-hosted SimReady table assets retain
  their actual geometry and triangle collisions, without a box proxy. Articulated table equipment is frozen
  at its authored assembly pose into a single kinematic table body. Measured usable panels exclude mounting
  holes, grommets and elevated shelves. Reset jointly samples a different table and feasible object placement, retrying smaller tables
  that cannot fit the sampled objects. Table variants switch on reset with their matching
  poses and measured surfaces; category and size requirements expose tray- and container-placement
  instructions only where evaluable: the object fits its target and the gripper. Instructions name objects in
  plain words without asset codes, the bowls by their color, and stand for every object and target of the names
  they use. A placement counts when the target carries the released object at rest.
  Scene-authored dome and distant lights supply Newton camera illumination through builder translation.
  Camera and object collection constants compose directly through config copies and replacements, without
  config factories or post-init scene generation. The robot preserves its original home pose, arm impedance and
  disabled self-collisions, preventing internal collision hulls from deforming the open Robotiq linkage.
  The flat catalog references 100 NVIDIA-hosted SimReady props. Infeasible placements retry concrete compositions
  while preserving the sampled cardinality. Ordinary USD configs and collision fragments declare the catalog; backend-owned
  ``sdf_mesh_reduction=0.75`` targets 75% fewer collision triangles and generates native SDFs while preserving the
  original visual meshes and receiver cavities. The known failing large plastic plate is excluded.
  Four solver substeps with refreshed contacts and a shared gripper/object contact response reduce finger penetration
  during closing, without changing actuator gains or the robot's initial pose.
  The robot support reuses the stainless SimReady table. Tables, support and movable objects need no
  Hugging Face dataset, custom uploads or ``VLA_BENCHMARKS_ASSETS_DIR`` resolver.
* Restored the OvPhysX presets for Franka cloth and soft-beam lifting, including camera variants.
  These presets explicitly bypass the compiled-stage cache to reduce startup time.
* Added the ``simready`` object preset to the lift and reorient environments, which spawns 100 graspable
  SimReady props in place of the primitive shapes (``presets=simready``). The props come from a SimReady search
  in the environment configuration, whose result is cached in ``simready_objects.json``. ``Isaac-Lift-Franka``
  rejects the preset, since its pre-grasp reset covers only the primitive shapes.
* Added G1 and GR1T2 teleoperation setup for OvPhysX and Newton, including portable GR1T2 kinematics,
  backend-specific actuators, collision preparation, and bounded action targets. OvPhysX and Newton preparation
  replaces the GR1T2 Pink action term with
  :class:`~isaaclab_tasks.contrib.pick_place.gr1t2_bounded_pink_action_cfg.GR1T2BoundedPinkIKActionCfg`;
  Isaac Sim PhysX keeps the Pink term. GR1T2 on Newton uses Newton's collision pipeline with implicit
  integration over two substeps, so the resting steering wheel settles and replays repeat.
* Added public OvPhysX and Newton selection while retaining Kit defaults and supporting
  standalone backend preparation without optional teleoperation configuration.
  Registered construction prepares the selected backend and preserves prepared configuration copies
  and serialized spawn callbacks. Newton preparation keeps the PhysX joint and body order, so
  observations and actions match Kit-recorded data.
* Prepared packing-table mesh collisions for standalone physics.
* Added the ``ovphysx`` physics preset to SO101 teleoperation.
* Added an RSL-RL SuperMimic agent and opt-in state observations to the shared G1 motion-tracking task, with differentiable manager-derived objectives and joint-space velocity integration.
* Added the ``newton_nerd`` physics preset to ``Isaac-Reach-Franka`` and ``IsaacContrib-Velocity-Flat-AnymalC``, and
  the ``newton_mjwarp_nerd`` physics preset to ``Isaac-Reorient-Cube-Allegro``. They run the tasks on neural robot
  dynamics models through :mod:`isaaclab_neural` and log their RSL-RL policies to the experiments
  ``reach_franka_nerd``, ``anymal_c_flat_nerd`` and ``allegro_hand_mjwarp_nerd``.
* Added the model definitions, fitting settings and recording environments of these models in the ``dynamics`` and
  ``record`` folders of the three tasks, registered as ``nerd_cfg_entry_point``, ``nerd_training_cfg_entry_point``
  and ``nerd_recording_cfg_entry_point`` for the scripts under ``scripts/neural``.
* Added the ``env_cfg_entry_point`` argument to :func:`~isaaclab_tasks.utils.hydra.resolve_task_config` and
  :func:`~isaaclab_tasks.utils.hydra.register_task`, which selects the registered environment configuration that
  a workflow composes.
* Added ``IsaacContrib-Factory-Variant-Franka`` with twenty reset-selectable assembly pairs,
  a shared validated reset-state bank, beta sampling, and point-cloud observations for a SimBa policy.
  The task used the public Newton/MuJoCo Warp backend without a custom Newton dependency.
  Explicit sampling seed, assembly order, and observation-only robot USD settings allowed compatible
  checkpoints to regenerate their input points without loading saved point clouds.
* Added fixed-base G1 wrist cameras, and hid the robot's head mesh from the OVXR render.
* Added an ``rgb`` preset to ``IsaacContrib-PickPlace-FixedBaseUpperBodyIK-G1-Abs`` that adds the
  wrist cameras, their XR camera panels (Kit ``--xr`` uploads capped at 10 Hz) and the head and wrist
  RGB images to its policy observations (``presets=rgb``). It re-renders three times after each reset
  (``num_rerenders_on_reset = 3``), so the images are not stale after a reset. The default renders
  only the head camera and keeps the policy observations state-only.
* Added the H2 + Sharpa tasks ``IsaacContrib-Pick-And-Place-Apple-H2-Sharpa`` and
  ``IsaacContrib-Pack-AGX-Orin-H2-Sharpa``, their ``-Eval`` registrations, and task-local GR00T N1.7 PPO agent configurations
  ``rlinf_gr00t_pick_and_place_apple_ppo_cfg`` and ``rlinf_gr00t_pack_agx_ppo_cfg``.
* Added shared H2 joint ordering and calibrated wrist cameras in the shared ``isaaclab_tasks.contrib.h2_sharpa.tabletop_env_cfg`` module.
  Newton's joint impedance controller tracks the 14 arm position targets with gravity compensation,
  and the joint-position action controls the 44 hand joints.
  Camera observations use the core RGB term with a fitted task-specific color response.
* Added task-owned phase tracking through stateful termination terms, with sparse rewards reading
  phase transitions independently of reward weights.
* Added attribution and license documentation for the Lightwheel CC BY-NC 4.0 scene assets.
* Added a FlashSAC configuration for the existing flat G1 velocity task.
* Reused the core Lift task's existing ``conditional_reset`` event as the reset-bank reference.
  It kept initialization-time validation, diversity selection, and the 10-episode success history.
  It used shared native storage, sampling, and public mask writers for replay and controller targets.
  Captured replay was validated on Newton/MJWarp.
* Added a selectable ``physics=newton_steel`` preset for ``IsaacContrib-TableTop-PickPlace-Franka``,
  sharing the tabletop collision and mesh-swapping configuration.
* Added manager-based ``IsaacContrib-Cartpole-Lidar`` and direct ``IsaacContrib-Cartpole-Lidar-Direct``
  tasks in :mod:`isaaclab_tasks.contrib.cartpole_lidar`. The policy reads two stacked lidar range
  images through the camera CNN. The critic still reads the joint state. Tiled capture requires the
  ``ovrtx`` extra.
* Added FlashSAC agent configurations for ``Isaac-Cartpole``, ``Isaac-Ant``, ``Isaac-Humanoid``,
  ``Isaac-Open-Drawer-Franka``, ``Isaac-Reorient-Cube-Allegro``, ``Isaac-Velocity-Flat-AnymalD``,
  ``Isaac-Velocity-Rough-AnymalD`` and ``Isaac-Velocity-Rough-G1``, available through ``rsl_rl_sac_cfg_entry_point``.

Changed
^^^^^^^

* Changed the contact response of the gripper and props in ``IsaacContrib-TableTop-PickPlace-Franka`` from 5 ms to
  MuJoCo's default 20 ms. The stiffer contact gave finger forces of several hundred newtons on some grasps.
* Changed the Kuka-Allegro Lift and Reorient ray-caster depth observations to clip missed rays at the
  2.5 m maximum depth instead of reporting non-finite values, matching the rendered cameras. Policies trained
  on the previous observations see different inputs for missed rays.
* Changed the gym entry point of ``IsaacContrib-PickPlace-GR1T2-Abs``,
  ``IsaacContrib-PickPlace-GR1T2-WaistEnabled-Abs``, ``IsaacContrib-PickPlace-Locomanipulation-G1-Abs``
  and ``IsaacContrib-PickPlace-FixedBaseUpperBodyIK-G1-Abs`` to
  :func:`~isaaclab_tasks.contrib.teleop_env.make_humanoid_teleop_env`, which prepares the selected physics
  backend and returns the standard :class:`~isaaclab.envs.ManagerBasedRLEnv`. Code that constructs the environment without that entry point should
  first call :func:`~isaaclab_tasks.contrib.teleop_physics_cfg.prepare_humanoid_teleop_environment`,
  which also applies the preset defaults to a configuration built without task resolution.
* Changed the G1 hand contact-sensor paths to name the ``left_hand``/``right_hand`` parent of the hand
  links in the Isaac 6.2 ``g1.usd``. Newton matches whole body paths, so it needs that parent; Isaac Sim
  PhysX and OvPhysX resolve the same links by name as before.
* Changed the SO101 IK-Abs teleoperation pipeline to use a full-pose clutch home. Its
  ``prepare_environment`` hook disables the reset joint noise for live teleoperation and HDF5
  recording; ordinary task construction keeps the joint-noise standard deviation of ``0.02``.
* **Breaking:** Switched supported contributed task defaults from Isaac Sim PhysX and RTX to OvPhysX and OVRTX.
  Install the ``ov`` extra (``uv run --extra ov`` or ``isaaclab[ov]``) for these defaults. Select
  ``physics=isaacsim_physx`` to retain the supported legacy physics path; cameras automatically select its
  compatible RTX runtime. Existing controls, timing, scene tuning and policy-facing articulation axes are preserved.
* Updated the coffee demo to open its Newton RTX kitchen view by default; ``--visualizer newton_gl`` selects
  the lightweight OpenGL tabletop view. RTX requires the ``ovrtx`` installation extra.
* Retained the three-argument Factory friction helper for legacy backend selections.
* Reused the existing G1 motion-tracking commands, events, rewards, terminations and no-hand USD asset for SuperMimic.
* Consolidated state integration and differentiable articulation kinematics in the shared task, removing the separate GenCoord/MaxCoord environments.
* Changed the ``newton_gl`` visualizer name to select ``newton`` without a deprecation warning, as it is an
  alternative spelling.
* Updated Newton tasks to synchronize state every solver step and removed obsolete parallel line-search settings.
* Removed the obsolete Kamino complementarity tolerance from the DR Legs solver preset.
* Changed the shared Reach, locomotion velocity and Allegro physics configurations to declare the neural presets
  next to the numerical solvers. Only tasks that set a model checkpoint can run them; the others reject the preset
  with a message that the task declares no model.
* Changed ``ReachEnvCfg`` and ``AnymalCFlatEnvCfg`` to hold ``sim.dt``, ``sim.render_interval`` and ``decimation``
  as preset alternatives for ``newton_nerd``. ``AnymalCFlatEnvCfg`` also holds its leg actuators, joint-target
  clipping and startup randomization events as alternatives. Resolve the configuration with
  :func:`~isaaclab_tasks.utils.hydra.resolve_task_config` or :func:`~isaaclab_tasks.utils.hydra.resolve_presets`
  before reading these fields. The ANYmal C navigation task takes its low-level configuration with the default
  presets resolved.
* Replaced NIST's task-local solver fault detector and reward clearing function with shared Newton MDP terms.
* Configured a first NIST reset event to zero complete solver-faulted terminal observation rows.
* Disabled static/kinematic-vs-kinematic SDF collision pairs (``include_static_kinematic_pairs=False``) and
  reduced MJWarp solver capacities (``njmax=1024``, ``nconmax=256``) in
  :class:`~isaaclab_tasks.contrib.nist.nist_env_cfg.NISTEnvCfg`, improving 4,096-env training throughput by ~31%
  with zero solver overflows.
* Updated the shared NIST task geometry, assembly profiles, contact screening, and reset-state restoration.
  Distinguished single-entry objects from multi-asset spawners during collision screening and state restoration.
  Kept the existing ``IsaacContrib-Factory-Franka`` registration and ``FactoryEnvCfg`` entry point.
  Training used full gravity and four physics steps per action; playback sampled uniformly from random starts.
  Robot, action, observation, and reset defaults changed; existing checkpoints are not guaranteed to work with
  these defaults. To replay an existing checkpoint, restore its saved environment and agent configuration,
  including the robot asset and observation ordering, rather than using the new defaults directly.
* Randomized fixed and held assembly materials after reset-time native variant selection so each selected
  variant retains the sampled contact properties during the episode.
* Used the shared reset-state sampler for NIST assembly variants while preserving the task's balanced reset-label and asset-variant sampling weights.
* **Breaking:** Renamed the reset-selectable assembly task to ``IsaacContrib-NIST-Franka`` and removed the old static Factory task. The ``IsaacContrib-Factory-Franka`` and ``IsaacContrib-Factory-Variant-Franka`` IDs and their Factory configuration entry points are no longer registered. Use ``IsaacContrib-NIST-Franka`` for training and playback.
* Changed Kit ``--xr`` head-panel uploads for the fixed-base G1 task to a 20 Hz cap.
* Changed the fixed-base G1 policy observation selection and XR camera feeds to presets. Programmatic
  callers should use ``resolve_task_config`` (or ``resolve_presets(cfg)`` after direct construction)
  before reading or modifying them. The resolved default keeps the state-only schema. Camera-panel
  upload caps do not change the camera sensor's sampling period.
* Changed the H2 tasks to refresh camera observations after resets with ``num_rerenders_on_reset = 2``.
* Configured the AGX and protective box surface appearance with OmniPBR material settings.
* Changed ``assemble_trocar`` to use the relative default checkpoint path
  ``.pretrained_checkpoints/rlinf/Assemble_Trocar``. Use ``--model_path`` for another checkpoint.
* **Breaking:** Replaced Lift's ``conditional_reset`` parameter ``success_monitor`` with
  ``reset_sampler``. Configure the shared ``isaaclab.envs.reset.ResetStateSamplerCfg``;
  use ``history_length`` for outcome history and ``scores`` for the selection policy.
* **Breaking:** Migrated NIST to ``ResetStateSamplerCfg`` and removed its legacy sampling
  classes and import aliases. Replace ``SamplerCfg(strategies=...)`` with
  ``ResetStateSamplerCfg(scores=...)`` using core ``BetaSamplingScoreCfg``.
  Use ``scores=[]`` for uniform sampling. The separate ``success_monitor_cfg`` configured
  the outcome history used for both reporting and scoring.
* Reduced the heterogeneous tabletop MJWarp constraint and contact buffers to 2048 and 512 per world, respectively.
* Switched the heterogeneous tabletop MJWarp default to pyramidal friction cones.
* Changed the ``newton_kamino`` preset of the velocity tasks to Kamino's SCC solver with sparse
  Jacobian and dynamics and the ``LLTBRCM`` bilateral solver, in place of the dense P-ADMM
  solver. ``Isaac-Velocity-Rough-G1`` with 4096 environments steps about 50x faster.
* Changed the default reference for ``Isaac-Motion-Tracking-G1`` to CR7 to match the pretrained
  example. Set ``env.commands.motion.motion_file`` to ``g1_spinkick.npz`` under the motion asset
  directory to continue training or playing spin-kick policies.
* Changed the flat G1 FlashSAC configuration to the tuned settings: a discount of 0.99, 64 updates per iteration,
  learning rates of 3e-4 with a cosine schedule, a short warm-up, an action range of 1 and left/right symmetry
  augmentation. It now reads the ``policy`` observation group, which the flat G1 environment provides.
* Moved the G1 symmetry augmentation settings into ``G1_SYMMETRY_CFG``, shared by the G1 PPO teacher and SAC agents.
* Updated lift, reorientation, handover, and selection-aware pose commands to supply plain
  component labels, converted to LEAPP dimension axes during export.
* Replaced the lift command's custom pose kind with the built-in quantity.
* Moved the MDP2 tasks ``Isaac-Cartpole-MDP2``, ``Isaac-Velocity-Flat-UnitreeGo2-MDP2``,
  ``Isaac-Velocity-Flat-WalkStand-UnitreeGo2-MDP2`` and ``Isaac-Lift-KukaAllegro-MDP2`` from ``isaaclab_tasks.mdp2``
  to :mod:`isaaclab_tasks_experimental.mdp2`. Their IDs are unchanged.

Deprecated
^^^^^^^^^^

* Deprecated the ``isaacsim_physx`` and ``isaacsim_rtx`` selectors, which run on Isaac Sim (Kit). Selecting them on
  the command line still works but emits a :class:`FutureWarning`.

Fixed
^^^^^

* Fixed the deformable and cloth Franka lift camera tasks accepting ``renderer=newton_optix``, which does not
  render deformable objects. They now reject it at config validation.
* Fixed the Humanoid AMP environment replacing the whole ``extras`` dict when computing observations, which dropped
  time-outs, episode logs and terminal observations set earlier in the step.
* Fixed the AutoMate assembly and disassembly ``curr_yaw`` attribute to request Euler angles in ``[0, 2*pi)``, which
  its yaw joint-limit mapping expects. With the signed default range, yaws between 180 and 235 degrees were mapped to
  negative values.
* Fixed the Factory nut-thread rotation success check to request Euler angles in ``[0, 2*pi)``, which
  ``factory_utils.wrap_yaw`` expects. With the signed default range, yaws between 180 and 235 degrees were counted as
  rotated.
* Fixed Kuka-Allegro Lift and Reorient ray-caster camera presets to mount on existing environment
  and palm frames and clip missed rays at the configured maximum depth.
* Fixed the SO101 teleoperation ``physx`` preset without Kit: it selects OvPhysX, with the grasp
  contact tuning of the task's Isaac Sim PhysX settings, instead of Isaac Sim PhysX.
* Fixed multitask manipulation PPO updates to preserve RSL-RL's separate loss and statistics dictionaries
  and report per-task rollout diagnostics as statistics.
* Reset NIST variant environments when MJWarp solver state becomes nonfinite, and zero their reward for that step.
* Fixed SimBa policy initialization for shaped action distributions.
* Recover NIST variant worlds with nonfinite actions, rewards, or returned observations before they reach the policy.
* Fixed the G1 depth-student distillation algorithm to follow the RSL-RL API pinned for SAC support: ``process_env_step``
  now returns the per-step logging values and ``update`` returns ``(loss_dict, stats_dict)``, so
  ``Isaac-Velocity-Rough-G1-Depth-Student`` trains instead of crashing in the runner.
* Fixed G1 symmetry augmentation on the velocity tasks: the waist yaw ``torso_joint`` and the Dex3 thumb rotation
  ``*_zero_joint`` now have explicit mirror signs, and the vector mirror factors are cached so the augmentation can run
  inside captured CUDA graphs, as SAC's updates do. The Dex3 hands are not mirror images, so finger mirroring is
  approximate.


31.0.0 (2026-11-19)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the ``newton_optix`` renderer preset for :class:`~isaaclab_newton.renderers.NewtonOptixRendererCfg`.
* Added Newton-based G1 whole-body motion tracking with server-hosted named reference data,
  asymmetric actor/critic observations, adaptive phase sampling and domain randomization.
  Episodes end at clip boundaries, and relative tracking rewards align to the current robot pose.
* Added :class:`~isaaclab_tasks.core.lift.config.franka_soft.agents.rsl_rl_ppo_cfg.FrankaClothCameraPPORunnerCfg`
  so ``Isaac-Lift-Cloth-Franka-Camera`` logs to its own experiment directory.
* Added ``Isaac-Cartpole-MDP2``, the Cartpole task written with :mod:`isaaclab_experimental.mdp2` and run by
  :class:`~isaaclab_experimental.envs.MDP2RLEnv` on Newton, in :mod:`isaaclab_tasks.mdp2`.
* Added ``Isaac-Velocity-Flat-UnitreeGo2-MDP2``, the Unitree Go2 flat velocity task written with
  :mod:`isaaclab_experimental.mdp2`, with its startup randomization and heading commands. Its play mode removes the
  random pushes.
* Added ``Isaac-Velocity-Flat-WalkStand-UnitreeGo2-MDP2``, which trains one Go2 policy in a scene where half of the
  worlds follow velocity commands and the other half stand still, with their own rewards.
* Added ``Isaac-Lift-KukaAllegro-MDP2``, the Kuka Allegro lift task written with :mod:`isaaclab_experimental.mdp2`,
  with its adaptive difficulty curriculum, curriculum gravity, and a reset bank of valid start states per world, all
  inside the step's CUDA graph. Its play mode starts the curriculum at its end, so a trained policy plays with
  gravity.

Changed
^^^^^^^

* **Breaking:** Changed the non-camera soft-beam ``rsl_rl`` experiment name from ``franka_soft`` to
  ``lift_soft``, matching the ``lift_cloth`` and ``lift_cable`` naming of the sibling tasks. This
  also moves the logs of the contributed ``IsaacContrib-Lift-Soft-Franka-Custom-Coupling`` task,
  which reuses the same runner config. Existing checkpoints remain loadable: update log and
  checkpoint paths that refer to ``logs/rsl_rl/franka_soft``, or pass
  ``--experiment_name franka_soft``.
* **Breaking:** Split the camera ``rsl_rl`` experiment name ``franka_deformable_camera``, which
  ``Isaac-Lift-Soft-Franka-Camera`` and ``Isaac-Lift-Cloth-Franka-Camera`` previously shared, into
  ``lift_soft_camera`` and ``lift_cloth_camera``. Because both tasks have identical observation and
  action shapes, a run of one task could silently load the other's checkpoint when replaying without
  an explicit ``--checkpoint``. Move runs out of ``logs/rsl_rl/franka_deformable_camera`` into the
  new per-task directories, using the ``task`` field of each run's ``run_manifest.json`` to tell them
  apart.
* Changed ``isaaclab_tasks`` to depend on ``isaaclab_experimental``, which provides
  :class:`~isaaclab_experimental.envs.MDP2RLEnv` for the :mod:`isaaclab_tasks.mdp2` tasks.

Deprecated
^^^^^^^^^^

* Deprecated the ``newton_renderer`` renderer preset in favor of ``newton_warp``, which names the Newton Warp
  renderer the same way as ``newton_optix``.

Fixed
^^^^^

* Authored compliant lift-object contacts with stiffness [2500 N/m] and damping [100 N*s/m], retaining the shared bucketed material randomizer.
* Fixed the task auto-import skipping packages whose names start with a blacklisted name, such as
  :mod:`isaaclab_tasks.mdp2` for ``.mdp``. Blacklisted names now match whole package names.
* Fixed :func:`~isaaclab_tasks.utils.hydra.resolve_presets` reassigning unchanged tuples, which failed on frozen
  dataclasses in the configuration tree.


30.5.0 (2026-11-18)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Enabled the minimal collision variant for Go2, ANYmal-D, and G1 29-DoF velocity tasks.
* Removed ``rigid_compliant_alm=True`` from the shoelace and GB300 Sharpa insertion VBD solver configurations;
  Newton now always uses compliant ALM.
* Loaded the G1 platform, ramp, and granular courses from server-hosted, self-contained, solid-color USD assets
  instead of generating terrain and textures at runtime. Included the dynamic PhysX particle initial
  state and contacts in a dedicated USD, and declared Newton MPM objects, solver coupling, SONIC gains,
  and control cadence through backend presets. Retained only device/readback initialization and the
  post-depth-initialization appearance switch at runtime. Demo commands remain unchanged.
* Selected courses through the existing ``platforms``, ``ramps``, and ``granular`` presets;
  removed the ``terrain_name`` field. Preserved explicitly supplied simulation and terrain
  configurations.
* Reused the core G1 velocity robot and depth-student defaults in the fixed-course demos,
  preserving their existing effort limits, full collision variant, and SONIC gain overrides.

Fixed
^^^^^

* Restored the original minimal G1 rough and flat environment and PPO configurations,
  including the flat task's ``policy`` observation group. Registered the visual
  locomotion deployment teacher separately as ``Isaac-Velocity-Rough-G1-29DoF``.


30.4.0 (2026-11-17)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a Newton (MuJoCo-Warp) physics preset to the assemble trocar task, selected with
  ``physics=newton_mjwarp``. PhysX remains the default.
* Added ``Isaac-Velocity-Flat-H2`` and ``Isaac-Velocity-Rough-H2`` with RSL-RL PPO configurations
  for training Unitree H2 velocity-tracking policies from scratch. Falls terminate on excessive
  root tilt, with an additional minimum root height on flat terrain.
* Added foot-flight, foot-separation, contact-conditioned knee-flexion, and walking yaw-momentum
  penalties for humanoid locomotion.
* The biped air-time reward optionally penalizes ongoing swings beyond its duration threshold.
* Enabled minimal collision geometry for H2 velocity tasks.

Changed
^^^^^^^

* **Breaking:** Replaced ``G1_29DOF_BODY_JOINT_INDICES`` and ``G1_DEX3_JOINT_INDICES`` in the assemble trocar
  config with ``G1_29DOF_BODY_JOINT_NAMES`` and ``G1_DEX3_JOINT_NAMES``. The observations now select joints by
  name, since the joint order differs between physics backends.

Fixed
^^^^^

* Fixed the assemble trocar task never advancing its stage. The ``update_stage`` reward term had weight 0, which
  the reward manager skips, so no stage reward or success termination was ever triggered.
* Added the RLinf patch weight syncer configuration required to start training.
* Matched the Newton trocar bore friction to PhysX's average-combine result without changing PhysX.
* Stiffened only the Newton trocar bore contact to prevent the obturator from penetrating the bore wall and wedging,
  while leaving the hand-facing grip colliders unchanged.
* Stiffened the Newton hand-trocar contact so the closed fingers no longer sink into and hook the held trocar, which
  kept the hand from releasing it during placement.
* Scoped the healthcare G1 and tray USD compatibility adaptations to the assemble trocar task instead of changing
  Newton's importer globally.


30.3.1 (2026-11-16)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the AMP humanoid tasks spawning and tracking the reference motion upside down by converting the motion loader's wxyz rotations to the library's xyzw convention in the reset root pose and the reference AMP observation.


30.3.0 (2026-11-14)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the ``IsaacContrib-Velocity-Rough-Asimov1`` velocity-tracking task for the Asimov-1 humanoid,
  using the shared velocity configuration, reward terms, and observation delay. Robot-specific terms
  include episode-aware swing heights, foot-height rewards relative to the last ground contact,
  whole-body angular momentum, and joint-zero calibration offsets owned by the action term.


30.2.0 (2026-11-11)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added tuned ``presets=newton_steel`` configurations to supported rigid-body tasks without changing their substep counts.
* Selected driven Franka assets for Steel and enabled parallel streams for the SO101 keyboard contact solve.


30.1.3 (2026-11-10)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the coupled tasks to import their couplers from :mod:`isaaclab_newton.physics.coupling`.

Fixed
^^^^^

* Fixed the Franka Pour curriculum gripper filtering each command against itself once joint actions processed in
  place.


30.1.2 (2026-11-07)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the Rizon coffee MPM solver to build through the instance :class:`~isaaclab_newton.physics.NewtonSolver` API.
* Migrated the NIST Franka actuator configurations to the canonical actuator and joint limit
  fields after the deprecated aliases were removed, preserving the distinct rated and solver limits.


30.1.1 (2026-11-05)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed command-line overrides of configuration class fields silently adding a misspelled field and leaving the
  intended field unchanged. Such an override now warns with the override and the missing field. Keys of
  dictionaries, such as a dictionary-based agent configuration, are not checked.


30.1.0 (2026-11-04)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added optional left/right data augmentation for MicroDuck walking, with servo-axis-aware observation and action reflection and no mirror loss.

Changed
^^^^^^^

* Promoted the locomotion-first recipe to the default ``IsaacContrib-Velocity-Rough-MicroDuck``
  task with 16,384 environments, earlier action smoothing, delayed standing, head-pose and
  center-of-mass curricula, a 0.5 rad/s yaw-tracking reward width, and left/right data augmentation
  without mirror loss. Kept the flat task's defaults unchanged.

Fixed
^^^^^

* Resolved MicroDuck symmetry observation columns from the observation manager's term names and dimensions,
  so same-width term reorderings are reflected correctly and unsupported terms or shapes are rejected.


30.0.0 (2026-11-03)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Placed generic reward, clearance termination and step-scheduled curriculum terms in the core MDP,
  keeping foot-support geometry in the velocity MDP modules.
* Declared the G1 teacher's static reward settings in ``G1Rewards`` and preserved the flat task's
  reward settings through explicit configuration overrides.
* Composed the G1 environments from scene, event, curriculum, termination and observation configurations,
  nesting the depth-camera configuration in its student scene and leaving environment initialization to supply
  asset-derived action scales and sole geometry.
* Moved G1 symmetry helpers alongside the other velocity-task robot symmetry modules.
* Reused the common depth-image observation with a G1 image-processing modifier, keeping observation
  group definitions inline in the observations configurations. Named groups by their contents: current
  proprioception, proprioception history, ray-cast height scans and depth images. Apply student supervision
  noise and reflected-camera overrides in the observations configuration's post-initialization hook.
* Declared the teacher's symmetry settings directly in its PPO algorithm configuration.
* **Breaking:** Renamed the flat G1 observation group from ``policy`` to ``proprio``. Update observation-group
  references and configuration overrides to use ``proprio``.
* Moved the G1 mesh-terrain preset into the G1 terrain configuration module.
* Removed the rough G1 actuator-path override, using the current default shared across physics backends.
  The configured implicit actuators retain their solver-owned drives.
* Read G1 sole geometry and reference torques from the asset during environment initialization,
  reusing configured actuator stiffnesses without loading USD while constructing configurations.
* **Breaking:** Replaced the legacy rough G1 configuration with the teacher configuration under
  ``Isaac-Velocity-Rough-G1``. Changed callers of ``Isaac-Velocity-Rough-G1-Teacher`` to use that task ID;
  callers of ``G1RoughEnvCfg`` and ``G1RoughPPORunnerCfg`` must use ``G1RoughTeacherEnvCfg`` and
  ``G1RoughTeacherPPORunnerCfg``. Preserved the teacher, depth-student and flat task settings.
* Changed the lift, locomotion, Franka pour, Rizon coffee and UR10 particle-push resets to write joint positions and
  velocities with ``write_joint_position_to_sim_index`` and ``write_joint_velocity_to_sim_index`` instead of the
  deprecated ``write_joint_state_to_sim_index``.

Removed
^^^^^^^

* **Breaking:** Removed the SKRL registration and recipe for ``Isaac-Velocity-Flat-G1``. Use
  ``--rl_library rsl_rl`` to train, play or export this task.

Fixed
^^^^^

* Updated the G1 teacher/depth-student terrain, rewards, action scales, actuator limits and mirror
  augmentation, including teacher-only checkpoint loading and per-step normalization.


29.1.1 (2026-10-31)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the GB300 insertion IK capture to :func:`newton_backend.capture_graph
  <isaaclab_newton.physics.newton_backend.capture_graph>`.

Fixed
^^^^^

* Fixed FORGE orientation clipping to use consistent Euler angle ranges, correcting roll motion near 180 degrees and preserving the yaw joint-limit convention.


29.1.0 (2026-10-28)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added automatic sample-budget scaling for MicroDuck walking with 4,096 environments per GPU, dividing the iteration budget, checkpoint interval, and fixed-step curriculum boundaries by ``WORLD_SIZE``. Added paired ``env.ngpus`` and ``env.nnodes`` Hydra overrides for explicit recipe scaling.

Changed
^^^^^^^

* Changed MicroDuck flat and rough walking to use the AGILE combined recipe by default, including with backlash.
  Custom tasks can retain the previous recipe by overriding the tracking rewards and action-rate curriculum
  and setting ``rewards.pose.params["standing_only"] = False``.
* Changed the contrib Newton tasks with custom solvers (GB300 insertion, Rizon coffee) to
  :class:`~isaaclab_newton.physics.NewtonSolver` subclasses selected by their solver configurations, and the
  MPM tasks to :func:`~isaaclab_newton.physics.reset_mpm_solver_state`.

Fixed
^^^^^

* Fixed MicroDuck rough-terrain progression for slow commands and direction changes by using accumulated walking and command tracking instead of net displacement.
* Fixed task interpolation resolution for dictionary agents when no extra Hydra options were supplied.
* Fixed Hydra 1.4 configuration composition and repeated task registration to avoid migration warnings
  while preserving replacement with the latest task configuration.


29.0.3 (2026-10-27)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the contrib Newton tasks to read Newton state, contacts and replication outputs from the physics manager's
  backend and replication outputs.

Fixed
^^^^^

* Fixed the SO-101 stacking pipeline for Isaac Capture 1.7 by removing the retired
  ``orientation_offset`` argument and calibration constant. Orientation follows the SDK's
  engage-relative clutch model seeded from the configured home transform, with the existing
  eight-element pose and analog-gripper action order preserved.


29.0.2 (2026-10-25)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed task asset lookups, coupled solver selectors, and teleoperation paths to follow the
  scene's clone template instead of assuming the default environment namespace.


29.0.1 (2026-10-22)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Kept the coffee demo's kitchen presentation out of the Newton physics model.


29.0.0 (2026-10-21)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Moved task visualizer presets into ``VisualizerCfg.backend``. Configure common view
  settings once with ``VisualizerCfg(..., backend=MultiBackendVisualizerCfg())`` instead of backend-specific
  viewer declarations or ``SimulationCfg.default_visualizer_cfg``. Unselected visualizer presets resolved to ``[]``.
* Composed standalone visualizer declarations before calling the core launcher, preserving declared backend options.

Fixed
^^^^^

* Preserved selected visualizers when copying Franka Pour and UR10 Particle Push task configurations.
* Preserved selected backends and window settings when reorientation play mode changed the camera pose.


28.3.0 (2026-10-20)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``action_rate_penalty_scale`` to ``Isaac-Shadow-Handover-Direct`` to optionally penalize changes of each
  hand's actions between steps for smoother motion; it is disabled by default.

Changed
^^^^^^^

* Changed ``Isaac-Shadow-Handover-Direct`` and ``Isaac-Shadow-Handover`` to start each episode with the object in a
  random hand (``randomize_start_hand``). Set ``randomize_start_hand=False`` for the previous fixed right-to-left
  start.
* Changed both handover tasks to start the object at the holding hand's goal point, 3 cm closer to the palm than
  before, and renamed the Direct ``goal_position_offset`` and the command's ``position_offset`` to
  ``hold_position_offset`` since it now sets both points.


28.2.0 (2026-10-19)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``visualizer=NAME[,...]`` alongside physics and renderer selectors. Accepted ``--physics``,
  ``--renderer``, and ``--visualizer`` (also ``--viz``) as aliases before task composition without
  forwarding preset names to Kit. Explicit selections took precedence over script defaults;
  conflicting selections reported an error. Custom visualizers used existing ``PresetCfg`` alternatives.
* Added ``MultiBackendVisualizerCfg`` in ``isaaclab_tasks.utils.presets`` for configurable viewer alternatives.
  Completed task selection before passing concrete configs to the runtime launcher.

Changed
^^^^^^^

* Changed the contrib Newton tasks to reach the physics manager through ``env.sim.backend_manager``.

Fixed
^^^^^

* Used the supplied command-line arguments when selecting the task for preset help, including repeated ``--task`` options.
* Preserved dictionary keys in discovered paths for nested preset alternatives.
* Preserved multiple configured viewers of one type and kept explicit viewer preset paths ahead of global selectors.


28.1.1 (2026-10-18)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* PhysX Franka soft and cloth scenes now route deformables through USD cloning within the shared scene
  clone plan, so each environment has a live deformable without a scene-wide physics replication switch.


28.1.0 (2026-10-17)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab_tasks.utils.hydra.is_task_run_launchable` to check one exact preset combination of a task.
* Added ``IsaacContrib-Velocity-Flat-MicroDuck``, a flat walking task using Newton MJWarp and BAM
  servos, with the original MicroDuck policy interface and an RSL-RL PPO configuration.
* Added ``IsaacContrib-Velocity-Rough-MicroDuck`` with gentle terrain, a terrain curriculum,
  and terrain-relative foot clearance.
* Added a ``backlash`` preset to the MicroDuck walking tasks for the robot with gearbox play,
  with output-side encoder observations and head-pose rewards.
* Added a non-learning Rizon-Sharpa coffee IK demo with coupled Newton MPM/MJWarp,
  a mounted spoon, a single scoop/pour/stir controller and per-world resets.
* Added physical soluble-coffee conversion, conservative colour transport and
  native grains and bounded liquid surfaces, including refracting water for RTX.
* Loaded a self-contained hosted asset bundle and a render-only kitchen shared
  by Kit and Newton RTX; retained Newton GL's tabletop scene and the native recorder.
* Added :func:`~isaaclab_tasks.utils.hydra.resolve_task_runs` to list the preset combinations a task can
  launch, one per distinct resolved config, rejecting those the env config or the launcher refuses.
* Added G1 platform, ramp, and granular terrain demonstrations with pretrained depth and SONIC policies,
  automatic checkpoint downloads, and RTX rendering through ``examples/g1_terrain.py``
  and ``isaaclab demo sonic``.
  Supported Isaac Sim PhysX and Newton MJWarp, with PBD and MPM respectively for granular terrain.
  Selected courses through a shared task preset and declared terrain materials and collision properties
  with standard spawner configurations.
  Kept pretrained depth and SONIC policy inference in the task's ``agents`` package.
  Shared spectator setup across the entry points, derived SONIC joint mappings from named joints,
  and used the launcher's selected CUDA device for PhysX particles and SONIC inference.
* Added a non-RL manager-based RJ45 insertion/extraction environment using spring-clip retention,
  native hydroelastic contact, a VBD cable, and CUDA-captured Newton IK.
* Added renderer-only data-center scenery for Kit/Newton RTX and one full-detail rack for NewtonGL.

Changed
^^^^^^^

* Reduced the coffee demo's bowl and water fill, used a shallow cup, and shortened
  the scoop-to-stir motion while retaining a minimum delivered dose.
* Increased physical coffee sampling with fewer rendering grains and adjusted
  spoon contact capacity and margins.
* Smoothed native liquid reconstruction and strengthened the dissolved coffee tint.
* Removed the cabinet visual material overrides from the direct and manager-based cabinet tasks to use the original asset materials.
* Updated the coffee demo to publish grains and liquid materials through the scene camera's shared RTX renderer. Authored its backdrop before camera initialization and removed its Newton RTX viewer subclass.
* Restored coffee geometry publication in GL frames and moved RTX publication to camera capture, including recording without a window. Kept liquid colors and grain widths on the GPU during RTX updates.

Fixed
^^^^^

* Loaded the coffee robot from its own asset bundle so the teapot/RJ45 environment
  override cannot select an incompatible prepared USD. Use
  ``ISAACLAB_COFFEE_ASSET_ROOT`` to select the coffee bundle, including ``Robot/``.
* Improved typed backend selector errors for tasks that do not expose selectable backend presets.
* Migrated the OVPhysX 0.7 presets for Allegro, Kuka-Allegro, and Shadow Hand tasks to explicit friction efforts matching their existing runtime actuator settings.
* Fixed SO-101 keyboard resets under PhysX when each environment contains multiple keyboard articulations, and aligned the keyboard pool with the 19 training variants.
* Fixed overly sensitive keyboard, gamepad, and SpaceMouse teleoperation in ``Isaac-Reach-Franka`` with the
  ``diffik`` and ``newton_ik`` presets. Full device input now commands 0.025 m and 0.025 rad per step, the
  same end-effector motion as ``IsaacContrib-Stack-Cube-Franka-IK-Rel``.
* Fixed the dual-Franka shoelace task loading assets from an untracked local directory by using
  the hosted Isaac Lab shoelace assets, configuring all six rod gain slots for Newton VBD, and
  enabling its contributed-environment smoke coverage.
* Fixed G1 terrain scene preparation to support runs without the Kit visualizer.
* Allowed stack, pick-place, and locomanipulation environments to load without the optional
  ``isaaclab_teleop`` package while preserving non-XR Isaac Teleop pipelines when it is installed.
* Fixed the Spot velocity environment's advertised Newton presets by removing the nonfunctional Kamino option.
* Added a soft rear fill light to improve visibility of the Sharpa RJ45 hand and connector in the data-center scene.


28.0.0 (2026-10-14)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Changed ``Isaac-Shadow-Handover-Direct`` and ``Isaac-Shadow-Handover`` to alternate
  their goal between the two hands after each completed transfer, continuing until
  timeout or an object drop.
* Added ``success_steps_required`` (20 cumulative steps inside the success distance; must be positive) to
  both workflows and ``goal_position_offset`` to the Direct configuration. The manager
  command's ``position_offset`` now uses each hand's local root frame instead of the
  object's initial position; update custom offsets for this frame change.
* Changed ``Metrics/success_rate`` to report ``goals / (goals + 1)`` and added
  ``Metrics/consecutive_success`` for the number of transfers per episode. Success rates
  from the previous single-goal task are not directly comparable; retrain policies for
  the alternating task objective.
* Changed the default recording view of both handover tasks to face one hand pair from the
  side instead of the gap between environment rows.
* Simplified task preset traversal and CLI help, preserving selection validation and deprecated-name warnings.
* **Breaking:** Consolidated task preset parsing and categories in ``isaaclab_tasks.utils.hydra``.
  Replace direct imports from ``isaaclab_tasks.utils.preset_cli`` and ``isaaclab_tasks.utils.preset_target``
  with imports from ``isaaclab_tasks.utils.hydra``; ``isaaclab_tasks.utils.setup_preset_cli`` stayed unchanged.


27.0.0 (2026-10-13)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a Franka Reach ``hold`` preset with end-effector pose-error feedback, a fixed episode goal,
  continued pose-success rewards, task-level Newton and Isaac Sim PhysX control profiles for
  quiet holding, and a separate RSL-RL experiment directory for its 38-input policies.
  Holding requires the Torch frontend and a trained or local holding checkpoint until pretrained
  policies are published. The environment browser filters domain presets by Warp compatibility
  and only offers pretrained checkpoints for declared published presets.
* Added a contributed dual-Franka shoelace task with Newton MJWarp/VBD coupling, contact-aware rewards,
  randomized resets, and an RSL-RL PPO configuration.
  Supported seven externally supplied shoe variants with mixed eyelet counts and baked USD friction,
  retaining Franka finger friction overrides for grasp retention.

Changed
^^^^^^^

* **Breaking:** Aligned Franka Reach with the shared reach success reward and reset behavior and increased
  RSL-RL PPO exploration to match UR10. Existing Franka Reach policies should be retrained for
  the updated task; continuous tracking evaluations can disable the success reward and termination.
  The default reward configuration now uses the shared ``RewardsCfg`` and no longer includes
  ``end_effector_position_tracking_fine_grained``; add that term explicitly for custom tracking tasks.
* Tuned Franka Reach arm damping per joint and used bounded initial joint offsets supported by
  both frontends to avoid concentrating reset samples at joint limits, while retaining the shared robot
  asset and finger drives.

Deprecated
^^^^^^^^^^

* Deprecated ``FrankaReachRewardsCfg`` while retaining its legacy rewards for existing imports.
  Use the shared Reach ``RewardsCfg`` and add ``end_effector_position_tracking_fine_grained``
  explicitly if needed.

Fixed
^^^^^

* Fixed DR Legs training with the Newton Kamino solver by constraining destabilizing
  initialization randomization and joint-position targets, terminating invalid joint states before observation,
  and preventing non-finite solver rewards from reaching the trainer.
* Tuned the DR Legs walking actions, actuator gains, observations, gait timing, rewards, and exploration noise for
  stable locomotion on Newton and PhysX, and separated the strict walk-success metric from command metrics.
* Fixed the Shadow Hand and Allegro Hand reorientation task videos missing the hands in play mode;
  they now record a close view of one hand and its cube.
* Fixed the reorientation goal cube displaying away from the hand, outside the recording view. It now
  follows the hand at ``goal_marker_offset`` from the in-hand position.
* Allowed non-string literal overrides to replace resolved preset values while preserving named preset selection.


26.0.0 (2026-10-12)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Updated both Franka drawer workflows with the existing EMA joint-position action,
  stronger motion and joint-limit penalties, increased arm damping, and 16-second episodes.
  Actions now map to soft joint limits and are smoothed before application. Retrain existing
  policies for the changed action semantics, rewards, and reset pose. Direct configurations
  now use ``arm_action`` in place of ``arm_joint_names`` and ``arm_action_scale``.
  The 0.3 rad/s actuator limit is not a hard physical speed bound in MJWarp.
* Gave both cabinet workflows light-brown satin fronts, a cream body, and bronze hardware
  using shared materials, without changing cabinet physics or the default floor.

Fixed
^^^^^

* Retracted the initial Franka shoulder pose in both cabinet workflows to prevent randomized
  hand poses from penetrating the lower cabinet doors and knobs with the shared Franka asset.
* Fixed the Anymal-C direct rough-terrain task loading its shingles material from the relocated Isaac Sim 6.2 asset path.


25.0.3 (2026-10-11)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed unintended stacking cubes in Agibot Toy2Box and upright mug place tasks, including
  their Mimic variants, by using a dedicated place scene configuration.


25.0.2 (2026-10-10)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the ``IsaacContrib-Factory-Franka`` asset configuration to author its Newton collision settings
  through collision and mesh-collision schema fragments instead of the deprecated
  ``CollisionPropertiesCfg`` / ``NewtonSDFCollisionPropertiesCfg`` cfgs. The authored USD is unchanged.
* Migrated bundled task configurations off the deprecated ``RigidBodyMaterialCfg`` alias to
  :class:`~isaaclab_physx.sim.spawners.materials.PhysxRigidBodyMaterialCfg` (configurations using
  PhysX-only friction/restitution combine modes) or
  :class:`~isaaclab.sim.spawners.materials.RigidBodyMaterialBaseCfg` (solver-common properties
  only), so loading these tasks no longer emits a ``DeprecationWarning``. The authored USD material
  attributes are unchanged.

Fixed
^^^^^

* Fixed the ANYmal symmetry augmentation in :mod:`isaaclab_tasks.core.velocity.mdp.symmetry.anymal` mirroring
  the wrong joints when the articulation's joint order is not the PhysX order, such as on the default Newton
  backend. The left-right and front-back joint permutations are now resolved from the joint names.
* Fixed missing RL configuration errors to suggest compatible ``--rl_library`` selections.
* Fixed the Shadow Hand ``randomized`` preset setting the hand and cube restitution to 1.0, which bounced the cube off
  the hand on PhysX and OvPhysX and slowed learning; it now keeps the unrandomized value of 0.0.
* Removed GL-only particle options from the Franka pour and UR10 particle push RTX playback configs.
  RTX used the particle appearance authored in the shared scene.
* Kept playback camera defaults on their existing configuration instead of rebuilding an RTX configuration
  from the same values. Removed the soft-body lift task's redundant window configuration subclass.


25.0.1 (2026-10-06)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Reduced Franka Pour's default particle density for higher simulation throughput while
  keeping ``env.source_fill_level=0.70`` as the default fill and the voxel size fixed at
  15 mm. Set ``env.scene.media.spawn.particles_per_cell=3`` and
  ``env.scene.media.spawn.jitter=0.0015`` to restore the previous particle density.
* Reduced the default UR10 Particle Push sparse-grid reservations to improve large-batch
  memory use and throughput while retaining bounded topology for CUDA graph capture. Set
  ``mpm_active_cell_count_per_world=3072``, ``mpm_leaf_node_count_per_world=512``,
  ``mpm_lower_node_count_per_world=64``, and ``mpm_upper_node_count_per_world=8`` to retain
  the previous reservation sizes.

Fixed
^^^^^

* Matched Franka Pour's invisible particle-only spill floor to the ground plane and extended
  the particle workspace to include it, so particles falling off the table remained counted as spills.
* Kept the UR10 Particle Push sparse-grid capacity hierarchy valid for small environment
  counts, including headroom for pile spreading in single-environment play and evaluation.
* Kept global entities out of Franka Pour and UR10 Particle Push's local-world reset masks
  when resetting all environments with a slice, fixing single-environment playback.
* Fixed the UR10 particle-push paddle and its visual becoming world-fixed during per-asset
  Newton cloning by authoring both inside the robot prototype. Paddle geometry overrides
  now live under ``scene.robot.spawn.paddle`` and ``scene.robot.spawn.paddle_visual``.
* Made Franka Pour's stationary table a static collider, retaining its collision geometry
  without adding unnecessary rigid-body degrees of freedom before the robot.


25.0.0 (2026-10-03)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the "Parsing configuration from" messages of :func:`~isaaclab_tasks.utils.load_cfg_from_registry`
  to ``logger.info``.
* **Breaking:** Changed Franka Reach and Reach-OSC to continuous pose tracking: success remained a
  reported metric but no longer ended the episode or awarded the terminal success bonus. Episodes
  ran until timeout. Requalify existing checkpoints because reward totals and episode lengths changed.
* Kept table colors static during training for lift and reorientation tasks, with success coloring in play.
  Set the pose command's ``success_vis_material_name`` to ``"table_material"`` to enable it during training.
* Updated the ARL drone navigation agent to use the current RSL-RL model configuration schema.
* Launch AutoMate workflows with the active uv Python and update runtime installation guidance.

Fixed
^^^^^

* **Breaking:** Corrected rigid Lift reset sampling and success-driven motion regularization without changing
  Kuka-Allegro rewards. Requalify existing Franka Lift checkpoints because the reset distribution changed.
  Training and play mode now propose aligned pre-grasps with probability 0.75 before bank rejection and
  sampling. Reported success covers this mixed reset distribution. For table-only evaluation, set
  ``env.events.conditional_reset.params.terms.reset_object_to_target.params.probability=0`` before startup.
* Preserve linked Isaac Sim source-build runtime setup in AutoMate training and evaluation subprocesses.


24.0.0 (2026-10-02)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``presets=minimal`` to Franka Reach and rigid Lift, selecting the ``FRANKA_MINIMAL_CFG``
  gripper-only colliders while preserving task controls and independent physics backend selection.

Changed
^^^^^^^

* **Breaking:** The UR10 particle-push task no longer opens a Newton GL visualizer in play mode. Pass
  ``--visualizer newton_gl`` to open one.
* :func:`~isaaclab_tasks.utils.setup_preset_cli` never takes a Hydra override as the value of an option whose
  value is optional: ``--video presets=newton_mjwarp`` uses the ``--video`` default and passes the override on.
* **Breaking:** Migrated maintained Franka Reach, Drawer, rigid and deformable Lift, and related
  contributed tasks to the main ``FRANKA_PANDA_CFG`` with backend-specific physics and full arm and
  gripper collisions. Existing checkpoints require requalification against the changed robot dynamics.

Fixed
^^^^^

* Fixed Franka Pour startup with the shared Franka asset by selecting its MuJoCo physics payload
  and removing the obsolete duplicate-mimic workaround.
* Corrected the Reach action and controller contracts for the shared asset.


23.1.0 (2026-10-01)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Stored the joint, body, and tendon indices of the Reorient, Cabinet, and locomotion direct tasks as
  device tensors, and precomputed their static joint limits and default arm pose, removing host-to-device
  index uploads and CUDA synchronizations from every physics substep. The public
  ``actuated_dof_indices``, ``finger_bodies``, ``finger_wrench_bodies``, ``arm_joint_ids``, and
  ``finger_joint_ids`` attributes, and the indices returned by
  :func:`~isaaclab_tasks.core.reorient.utils.resolve_actuated_tendons`, are now ``torch.long`` tensors
  instead of lists. Call ``.tolist()`` where a list is needed.
* Switched the Reorient, Cabinet, and locomotion direct tasks from the deprecated articulation target
  setters to ``articulation.actuators.target_command``.
* Logged the Cabinet, locomotion direct, Lift deformable and cable, and Fourbar pole success metrics as
  0-d device tensors instead of synchronizing with ``.item()`` on every reset. Call ``.item()`` where a
  float is needed.
* Changed :meth:`~isaaclab_tasks.core.reorient.utils.EpisodeErrorRecorder.reset` to compute its statistics
  without a host synchronization. Once any error has been recorded, it returns NaN statistics instead of an
  empty dictionary when none of the selected environments has a sample. Check the values with
  :func:`torch.isnan` instead of testing for missing keys.
* Stacked the Lift contact sensor forces so :func:`~isaaclab_tasks.core.lift.mdp.contacts` and
  :func:`~isaaclab_tasks.core.lift.mdp.contact_count` take one norm per call instead of one per sensor.
* Precomputed the ANYmal symmetry augmentation as one cached column permutation and sign tensor per
  transform, removing the per-minibatch index and sign uploads (about 1.5 ms to 0.15 ms per call).
* Cached the locomotion walk-target offset and sampled Lift reset offsets through the shared
  :func:`~isaaclab.utils.math.sample_uniform_from_ranges` helper,
  and read the Reorient goal directly
  from the command buffers instead of concatenating the command on every access.

Fixed
^^^^^

* Fixed the lift table missing from OVRTX and Newton Warp camera images. The table is now visible scene
  geometry that the pose command tints by success through the optional ``success_vis_material_name`` and
  ``success_vis_colors`` settings of :class:`~isaaclab_tasks.core.lift.mdp.ObjectUniformPoseCommandCfg`.
* Used resolved callable defaults when constructing manager terms instead of duplicating defaults in constructors.
* Fixed direct handover action application with device-resident tendon indices.


23.0.0 (2026-09-30)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab_tasks.core.velocity.mdp.rewards.feet_air_time_variance`, penalizing an
  uneven swing/stance split between a biped's feet.

Changed
^^^^^^^

* Enabled the heterogeneous shapes preset by default for KUKA–Allegro tasks with OvPhysX. Select the ``cube`` preset explicitly to retain the previous homogeneous object setup.
* Changed ``Isaac-Velocity-Flat-Cassie``, ``Isaac-Velocity-Rough-Cassie`` and
  ``Isaac-Velocity-Flat-H1`` to include the new ``air_time_variance`` reward term, which fixes the
  tilted gait these tasks otherwise converge on. Policies trained on them will differ from ones
  trained before this change; set the weight to ``0.0`` to recover the previous reward.
* Changed ``Isaac-Velocity-Flat-UnitreeGo2`` and ``Isaac-Velocity-Rough-UnitreeGo2`` to add a
  ``base_height_l2`` reward term at weight ``-30.0`` (rough, height-scanner adjusted) and disabled
  on flat via ``sensor_cfg=None``. Without it, Go2's leg colliders let a policy rest its weight on
  the legs and collect the full episode-length alive bonus from a permanent crouch, since torso
  contact never fires and flat-orientation reward can't see it.
* Changed ``action_rate_l2`` on both tasks from the shared default of ``-0.01`` to ``-0.005``. The
  stronger penalty locked one hind foot into a low-amplitude, dragging gait on flat terrain with
  the Newton backend. Policies trained on these tasks will differ from ones trained before this
  change.

Removed
^^^^^^^

* Removed the unsupported ``Isaac-Reorient-Franka`` task and its environment configuration. Migrate custom
  reorientation experiments to a maintained task or keep a local copy of the old configuration.

Fixed
^^^^^

* Stabilized the DR Legs Kamino P-ADMM preset by disabling its driven-joint effort limit; PhysX retained
  the 3.1 N m limit.


22.0.0 (2026-09-29)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the Kuka Allegro Lift camera observations to use the shared
  :class:`~isaaclab.envs.mdp.observations.image_rgb`,
  :class:`~isaaclab.envs.mdp.observations.image_depth`, and
  :class:`~isaaclab.envs.mdp.observations.image_segmentation` terms and to emit raw camera images, uint8 for
  color. The spatial-softmax policy model now applies the fixed-range normalization, including in
  exported JIT and ONNX policies, which cuts rollout image memory 4x. Existing RGB and depth checkpoints loaded
  unchanged; policies exported before this change expect normalized images. Albedo observations
  now discard the unused alpha channel; keep ``vision_camera`` for existing four-channel albedo
  policies, or retrain with the three-channel observation.
* Disabled the RSL-RL per-step NaN check for the Kuka Allegro camera runners.
* Enabled the calibrated ``robot_pov_cam`` as a head-locked XR picture-in-picture
  panel for the G1 locomanipulation and fixed-base upper-body IK tasks. Fixed-base
  G1 gained a camera sensor for PiP without changing its policy observations.
  XR runs with enabled PiP now require ``--num_envs 1``. To retain multi-environment
  XR operation, set ``env.isaac_teleop.xr_camera_feeds=[]`` to disable PiP without
  removing the camera sensor or recorded observations.
* **Breaking:** Changed the canonical render task's unset ``BENCHMARK_MODE`` default to
  ``None``, disabling benchmark animation and scope profiling. Set ``BENCHMARK_MODE=render``
  to retain direct posing or ``BENCHMARK_MODE=physics_render`` for actuator tracking;
  scope timings remained opt-in through their profiling flags. Renderer sweep users must
  also set an explicit benchmark mode to collect timings.

Removed
^^^^^^^

* Removed the ``partition_bounds_marker_min`` and ``partition_bounds_marker_max`` scene
  entries from ``Isaac-Lift-Cable-Franka`` and ``Isaac-Lift-Cable-Franka-Camera``. Those
  millimetre-scale cubes pinned each Isaac RTX scene partition to the workspace as a
  workaround for Kit RTX not refreshing animated ``UsdGeom.BasisCurves`` bounding boxes
  (OMPE-105749 / NVBug 6602254). Custom environments that copied the markers can drop
  them; ``test_franka_cable_partition_bounds.py`` remains as the regression guard.
* **Breaking:** Removed ``isaaclab_tasks.utils.hydra_task_config``. Call
  :func:`~isaaclab_tasks.utils.resolve_task_config` and pass the returned ``(env_cfg, agent_cfg)`` to your
  entry function.
* **Breaking:** Removed ``isaaclab_tasks.utils.hydra.parse_overrides`` and
  ``isaaclab_tasks.utils.hydra.apply_overrides``. Pass the same command-line tokens to
  :func:`~isaaclab_tasks.utils.resolve_task_config` through its ``overrides`` argument.

Fixed
^^^^^

* Added the missing ``ovphysx`` physics preset to ``Isaac-RenderBenchmark-Franka-Cabinet``
  and enabled automatic ``physx`` selection to use OvPhysX when running without Kit.


21.3.0 (2026-09-28)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``class_type`` to the environment configs that use a custom environment class, naming that class.
* Added a ``valid`` mask argument to :meth:`~isaaclab_tasks.utils.success_monitor.SuccessMonitor.success_update`
  so callers can skip outcomes without filtering them first.

Changed
^^^^^^^

* Avoided scalar uploads and CUDA synchronization in indexed task resets and sampling masks.
* Replaced per-step host reads of scene-entity selections in task terms with device gathers.
* Removed the ``carb`` imports from the factory, AutoMate, deploy, and NIST tasks; factory and AutoMate set
  gravity through the physics manager.
* Changed the stack task's ``randomize_visual_texture_material`` event to seed Replicator with ``env.cfg.seed``
  when set, since the environments' ``seed()`` no longer does.
* Removed per-step host synchronizations from the Lift progress rewards.
* Disabled point-cloud markers in the Lift observation config. Drawing every point each step was
  costly and, with RTX rendering, put the markers into camera images. Set
  ``observations.perception.object_point_cloud.params["visualize"] = True`` to draw them.
* Stored Cartpole direct joint indices on the device, removing host-to-device index uploads and CUDA
  synchronizations from its observations, rewards, terminations, resets, and effort writes.
* Removed redundant action copies in the Cartpole and Reorient direct tasks.
* Made :class:`~isaaclab_tasks.utils.success_monitor.SuccessMonitor` updates free of host synchronizations,
  removing about 8.5 synchronizations per step from the Lift camera task.
* Changed :meth:`~isaaclab_tasks.utils.success_monitor.SuccessMonitor.get_mean_success_rate` to return a 0-d
  tensor instead of a Python float, so per-step logging does not synchronize. Call ``.item()`` where a float
  is needed.
* Stored Pendulum MARL joint indices on the device, removing host-to-device index uploads and CUDA
  synchronizations from its terminations, resets, and effort writes.
* Logged the Cartpole direct and Pendulum MARL success rates as device tensors instead of synchronizing
  with ``.item()`` on every reset.


21.2.0 (2026-09-27)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed camera tasks to use the per-modality image terms :class:`~isaaclab.envs.mdp.observations.image_rgb`,
  :class:`~isaaclab.envs.mdp.observations.image_depth`,
  :class:`~isaaclab.envs.mdp.observations.image_normals` and
  :class:`~isaaclab.envs.mdp.observations.image_segmentation` instead of the removed
  ``isaaclab.envs.mdp.image``.
* Changed the Cartpole camera, Kuka Allegro ``vision_camera`` and drone VAE observations to use the
  shared normalizers and frame stack in :mod:`isaaclab.utils.images`. Observation values are unchanged,
  except that NaN depth is now replaced like infinite depth.
* **Breaking:** Removed ``frame_stack`` from the manager-based Cartpole camera environment
  configuration. Set it on the image term instead, e.g. ``env.observations.policy.image.params.frame_stack=4``.
  The direct Cartpole camera environment keeps its ``frame_stack`` field.

Deprecated
^^^^^^^^^^

* Deprecated :class:`isaaclab_tasks.core.cartpole.mdp.CameraImageStack`. Use ``image_rgb``,
  ``image_depth`` or ``image_segmentation`` with ``channel_first=True`` and ``frame_stack``.

Fixed
^^^^^

* Handled full and strided reset slices in sampled deformable observations and deployment noise models.
* Used existing device indices for multitask reset slices without implicitly converting caller-provided indices.
* Preserved full and partial slices in task reset events, curricula, and commands, using selected data
  shapes or slice bounds when only a batch size was required.
* Fixed keyboard reset-buffer partial batches to sample distinct environments across the full scene
  instead of favoring its first clone variants. Buffer capacity was unchanged.


21.1.1 (2026-09-26)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated Cartpole camera observations to use shared fused image normalization, including direct
  channel-first output conversion where needed.

Fixed
^^^^^

* Removed the redundant backend-specific Jacobian refresh from the NIST
  ``reset_end_effector_around_asset`` event. Articulation data refreshes forward kinematics on demand
  after joint writes, avoiding access to ``root_physx_view`` on OVPhysX.
* Fixed the Cartpole camera observations reading the sensor's ``ProxyArray`` directly, which left
  colorized semantic segmentation unscaled.
* Corrected the SO101 Keyboard task's initial pose for the SysID asset: rotated
  the robot base toward the keyboard and restored the task's zero joint-position
  reset-IK seed. Shared SO101 defaults, actuator parameters, and reset IK budgets
  remained unchanged. Removed the need for a manual task-specific base rotation.
* Fixed :func:`~isaaclab_tasks.contrib.stack.mdp.terminations.cubes_stacked` reporting success for a
  cube that is still falling: the check tested an instantaneous configuration, which a dropped cube
  satisfies on the way down. Cubes must now also be at rest, controlled by the new ``max_lin_vel``
  argument (default ``0.05`` m/s). Reported stack success rates drop slightly as a result; pass
  ``max_lin_vel=None`` to restore the previous behaviour.


21.1.0 (2026-09-24)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a ``benchmark_mode`` option to the ``Isaac-RenderBenchmark-Franka-Cabinet`` task, read from the
  ``BENCHMARK_MODE`` environment variable. The default ``"render"`` mode wrote analytic joint poses after
  physics and required ``scene.lazy_sensor_update=True`` so rendering followed the pose write.
  Isaac RTX direct posing also rejected visualizers that pumped the Kit app; use ``--visualizer none``.
  Set ``BENCHMARK_MODE=physics_render`` to preserve actuator-driven animation. Both modes still stepped physics.
  The renderer sweep enabled physics and render timers and reported per-frame and combined timings
  from the profiling JSON file.

Changed
^^^^^^^

* Changed the reach table collider, the UR10 particle-push colliders, and the NIST factory Newton
  Franka rigid-body properties to author their physics schemas with schema fragments
  (:class:`~isaaclab.sim.schemas.UsdPhysicsCollisionCfg`,
  :class:`~isaaclab_newton.sim.schemas.NewtonCollisionCfg`, and
  :class:`~isaaclab_newton.sim.schemas.MujocoRigidBodyCfg`) instead of the deprecated legacy
  property configs, so loading these tasks no longer emits their ``DeprecationWarning``. The
  authored USD is unchanged. Configurations that tune these spawner slots in place should select
  the fragment that owns the field (e.g. the :class:`~isaaclab_newton.sim.schemas.NewtonCollisionCfg`
  entry of the UR10 particle-push ``collision_props`` list for ``contact_margin``).

Fixed
^^^^^

* Fixed the Kuka Allegro wrist camera rendering from its reset pose for the whole episode in the
  ``duo_camera`` presets. The camera is mounted on the palm, so ``update_latest_camera_pose`` is now
  enabled and its rendered view follows the arm.
* Fixed :func:`~isaaclab_tasks.contrib.forge.forge_utils.change_FT_frame` applying the inverse rotation and the
  wrong lever-arm sign when re-expressing a force/torque reading in another frame. The FORGE force observation
  is unchanged because the environment uses identity rotations and only consumes the force components.


21.0.3 (2026-09-23)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Increased the MJWarp line-search iteration limit for lift tasks to prevent solver overflow warnings from
  degrading simulation performance in contact-rich states.
* Fixed the KukaAllegro Lift and Reorient camera tasks defaulting to state-based
  RSL-RL actors. They now select the single-camera CNN actor without requiring
  an explicit ``single_camera`` preset.


21.0.2 (2026-09-22)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Reused the default ground plane for the Franka Pour and UR10 Particle Push MPM tasks instead of
  adding task-specific MPM ground colliders.


21.0.1 (2026-09-21)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added TorchRL PPO agent configurations (``torchrl_cfg_entry_point``) for the ``Isaac-Cartpole`` and
  ``Isaac-Cartpole-Direct`` tasks, including clipped value loss and adaptive KL learning rates.

Changed
^^^^^^^

* Unified the coding style of the core task packages: module docstrings, section banners, import style, gym
  registration layout, stub (``.pyi``) layout and ``ManagerTermBase`` constructor signatures now follow one convention.
* Moved the duplicated ``survival_success_rate``, ``terminated_penalty``, ``joint_pos_target_l2``,
  ``DifficultyScheduler`` and ``initial_final_interpolate_fn`` terms to :mod:`isaaclab.envs.mdp`. The task ``mdp``
  packages re-export them, so ``mdp.<term>`` references and wildcard imports keep working. Import them from
  :mod:`isaaclab.envs.mdp` instead of the task packages.
* Unified the import style of the core task packages: relative imports within a task package, absolute imports
  across packages.
* Renamed the helpers shared across modules that carried a leading underscore: ``ResetDatasetSampler`` and
  ``configure_mpm_capacities`` (Franka pour), ``nearest_grasp_to_tcp_quat`` (Franka pour), ``build_gr1t2_pickplace_pipeline``
  (pick-place), ``offset_body_pose`` (multitask manipulation), ``FONT_5X7`` (keyboard), ``get_delta_dof_pos`` (factory and
  AutoMate control) and :func:`isaaclab_tasks.utils.hydra.user_stacklevel`. Drop the underscore at the call sites.
* Moved the fourbar-pole ``joint_pos_cos`` and ``joint_pos_sin`` observation terms from ``mdp/rewards.py`` to
  ``mdp/observations.py``; they remain available as ``mdp.joint_pos_cos`` and ``mdp.joint_pos_sin``.
* Shared the physics, camera and asset presets of the direct and manager-based cartpole, Ant and Humanoid tasks
  through new ``cartpole_common``, ``ant_common`` and ``humanoid_common`` modules instead of duplicating them.
* Renamed the private ``_FrankaSoftSceneCfg`` and ``_FrankaSoftCameraSceneCfg`` scene configurations of the Franka
  soft-body tasks to the public ``FrankaSoftBaseSceneCfg`` and ``FrankaSoftBaseCameraSceneCfg``.
* Replaced the deprecated ``viewer`` settings of the handover and Franka soft-body tasks with
  ``sim.default_visualizer_cfg``.
* Registered a default agent for the ``Isaac-Shadow-Handover``, ``Isaac-Lift-Cable-Franka`` and
  ``Isaac-Lift-Cable-Franka-Camera`` tasks.

Fixed
^^^^^

* Fixed the lift ADR curriculum interpolating the point-cloud noise upper bound towards ``-0.01`` instead of ``0.01``.
* Fixed the ``LiftEnvCfg`` configuration class missing the ``@configclass`` decorator.
* Fixed the keyboard typing command importing ``SuccessMonitor`` from the lift package instead of
  :mod:`isaaclab_tasks.utils.success_monitor`.
* Fixed the in-hand reorientation keypoint helpers rebuilding constant corner offsets on the device every step, and
  the lift deformable and cable out-of-bounds terminations allocating constant bound tensors every step.
* Fixed the lift, handover and reorientation tasks rebuilding per-step index and origin tensors with ``repeat`` where a
  broadcast suffices.
* Fixed docstrings stating a ``(w, x, y, z)`` quaternion order in the lift, handover, deploy and keyboard task
  packages; Isaac Lab uses ``(x, y, z, w)``.
* Fixed ``Isaac-Cartpole-Camera`` and ``Isaac-Cartpole-Camera-Direct`` accepting
  ``presets=newton_renderer`` together with a ``simple_shading_*`` data type, which the Newton Warp
  renderer cannot produce: the run failed only at environment construction, after the simulator had
  started. The combination is now rejected during config resolution. Use ``presets=newton_renderer,rgb``,
  or keep the shading data types on an RTX backend with ``presets=isaacsim_rtx,simple_shading_full_mdl``.
* Fixed the Shadow Hand camera and Lift reorientation tasks rejecting Newton Warp ``rgba``, ``rgb_hdr``,
  and ``albedo`` outputs that the renderer supports.


21.0.0 (2026-09-20)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Moved assets and sensors in maintained Direct tasks under ``cfg.scene`` and removed
  their explicit ``_setup_scene`` methods. Update paths such as ``cfg.robot_cfg`` and
  ``cfg.tiled_camera`` to the corresponding declared scene fields, such as ``cfg.scene.cartpole`` and
  ``cfg.scene.tiled_camera``. Reorientation configs using asymmetric observations must declare
  ``cfg.scene.joint_wrench``.
* Changed the task configurations to author physics schemas with composable schema fragments
  (e.g. :class:`~isaaclab.sim.schemas.UsdPhysicsRigidBodyCfg` plus
  :class:`~isaaclab_physx.sim.schemas.PhysxRigidBodyCfg`) instead of the combined legacy
  property configs. Spawner slots now take a bare fragment or a list of multiple fragments, and the non-USD ``fix_root_link``
  and ``ensure_drives_exist`` knobs moved from the legacy config onto the spawner. The authored
  USD attributes are unchanged. Task configurations that copy these snippets should replace
  ``RigidBodyPropertiesCfg`` / ``CollisionPropertiesCfg`` / ``MassPropertiesCfg`` /
  ``ArticulationRootPropertiesCfg`` / ``JointDrivePropertiesCfg`` with the fragment for the USD
  namespace that owns each field.
* Changed the task configurations that tuned a shipped robot configuration in place to select the
  owning fragment (e.g. ``self.robot.spawn.rigid_props.disable_gravity``) and to set
  ``fix_root_link`` on the spawner, following the new shape of the spawner slots.


20.3.2 (2026-09-18)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the Franka Pour task selecting the primitive robot collider variant,
  which omitted the arm collision meshes required by the task.
* Fixed Franka Lift and Reorient reset sampling with updated Franka assets by explicitly selecting the convex-hull
  arm colliders used by the tasks' clearance criteria.


20.3.1 (2026-09-17)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a ``newton_mjwarp`` branch to ``DigitPhysicsCfg``, so the Digit velocity tasks run on the
  Newton backend with ``presets=newton_mjwarp``. Gated on that preset: ``self_collision_enabled``
  (the asset authors ``enabledSelfCollisions=False`` and ``DIGIT_V4_CFG`` sets no
  ``articulation_props``, so Newton filters all 253 intra-articulation shape pairs). An armature
  floor for the ten joints below MJWarp's observed stability threshold (expressed as a second
  actuator group) and ``entropy_coef = 0.005`` apply on **both** backends, consistent with #7607's
  direction of not special-casing PhysX for values that do not hurt it there.

Fixed
^^^^^

* Fixed 32 ``CollisionAPI`` prims on Digit's RealSense camera decoration meshes -- glass, USB-C and
  case halves -- becoming collision shapes. This applies on **both** backends, so the PhysX contact
  behaviour of the Digit tasks changes: those 32 shapes no longer collide.
* Fixed Franka deformable lift tasks to select the Menagerie robot's MuJoCo physics payload under
  Newton while retaining its PhysX payload for PhysX presets.


20.3.0 (2026-09-12)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the ``Isaac-RenderBenchmark-Franka-Cabinet`` direct task, an animated Franka-and-cabinet scene with no
  policy or reward used to compare rendering backends under ``scripts/benchmarks/benchmark_renderer.py``.

Changed
^^^^^^^

* Moved benchmark-only tasks into a new ``isaaclab_tasks.benchmark`` package so they are no longer mixed in with
  the trainable ``core`` and ``contrib`` task families. The ``IsaacContrib-Reorient-Cube-Shadow-Camera-Benchmark-Direct``
  task id is unchanged, but its configuration moved from
  ``isaaclab_tasks.contrib.reorient.config.shadow_hand.shadow_hand_camera_benchmark_env_cfg`` to
  ``isaaclab_tasks.benchmark.shadow_hand_camera.shadow_hand_camera_benchmark_env_cfg``. Code that imports the
  configuration class directly must update the import path; code that resolves the task through ``gym.make`` or
  ``load_cfg_from_registry`` needs no change.


20.2.0 (2026-09-11)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added task-owned loading of published Shadow Hand camera feature-extractor checkpoints during playback.

Fixed
^^^^^

* Restored Newton-backed visualizers for Agibot place tasks after the robot asset's reversed joint ordering was
  corrected. Newton physics remains unsupported because of an incompatible generated collision mesh.
* Used the legacy instanceable Franka asset for PhysX Reach tasks to preserve link collisions without
  de-instancing or large-environment performance regressions.


20.1.3 (2026-09-10)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed environment-coupled agent variants to participate directly in the shared preset resolution pass through
  each library's canonical ``<library>_cfg_entry_point``. Commands selecting Cartpole camera features or showcase
  observation/action spaces now need only ``presets=<name>`` and no preset-specific ``--agent`` value.
* Removed the default XR camera PiP from the G1 locomanipulation task. Neither the locomanipulation
  nor fixed-base G1 task creates a PiP panel by default, preventing the articulated head camera from
  capturing the panel and producing a recursive view. The locomanipulation task retains its recorded
  robot camera.

Deprecated
^^^^^^^^^^

* Deprecated the ``diffik_abs`` preset on ``Isaac-Reach-Franka-OSC``. The OSC action term replaces the
  arm-controller presets, so on this task the preset only zeroed the action-magnitude reward weight, which
  removed the sole regularizer on the raw pose targets. The preset now resolves as a no-op and emits a
  :class:`FutureWarning`; it will be removed in a future release. Migration: drop ``presets=diffik_abs``
  from ``Isaac-Reach-Franka-OSC`` commands.

Removed
^^^^^^^

* Removed registry-side agent/preset compatibility metadata and agent auto-selection. Removed ``agent_library`` from
  :func:`~isaaclab_tasks.utils.setup_preset_cli`; agent configuration families should declare matching root-level
  :class:`~isaaclab_tasks.utils.PresetCfg` alternatives instead.

Fixed
^^^^^

* Added an early validation error when Agibot place tasks use Newton-backed visualizers, whose shadow-model importer
  does not support the reversed gripper joints in the robot USD. Use ``--visualizer kit`` with Isaac Sim PhysX, or
  ``--visualizer none`` for headless execution.
* Reduced the default Agibot place environment count from 4096 to one and enabled physics replication to prevent
  interactive tools from exhausting host memory. Use ``--num_envs`` to configure a larger batch when needed.
* Fixed unexpected Franka Reach motion before teleoperation input by configuring backend-native gravity control
  for the differential and Newton IK presets.
* Fixed Franka Reach links intersecting the table on PhysX by enabling the Menagerie asset's convex link colliders.
* Fixed ``Isaac-Reach-Franka-OSC`` dropping the Franka Menagerie solver joint velocity limit. The effort
  actuator copied the deprecated ``velocity_limit_sim`` alias instead of ``joint_velocity_limit``, so the
  arm ran without a velocity clamp and could reach joint speeds that destabilize the simulation.
* Fixed ``Isaac-Reach-Franka-OSC`` inheriting the controller-keyed teleop device presets of ``Isaac-Reach-Franka``;
  the OSC task now always uses the default (empty) teleop device set.
* Added task-specific installation guidance when loading a task configuration failed because a Pink IK dependency
  was missing, including the standard Windows installation's missing Pinocchio dependency.


20.1.2 (2026-09-09)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Reduced direct locomotion step and reset overhead by staging actions once per environment step,
  avoiding duplicate articulation resets, redundant state copies, and separate joint-state writes.
* Added preset-specific RSL-RL checkpoint discovery for the ResNet18 and Theia-Tiny Cartpole camera policies.
* Fixed the SO-101 joint-teleop cube-stack task often failing to auto-reset after a completed
  stack. The success termination accepted the gripper as open only within 0.2 rad of
  ``SO101_GRIPPER_OPEN``, which is the top 0.2 rad of the jaw's 1.92 rad range, so a leader arm
  whose calibrated full-open reading fell short never triggered success. The tolerance is now
  0.5 rad, which still requires more opening than releasing a cube needs.
* Defaulted the SO-101 cube-stacking tasks to the PhysX backend, so the gripper no longer
  penetrates the cubes and grasps hold. ``IsaacContrib-Stack-Cube-SO101-v0``,
  ``IsaacContrib-Stack-Cube-SO101-IK-Abs-v0``, and
  ``IsaacContrib-Stack-Cube-SO101-Joint-Teleop-v0`` previously resolved to Newton MJWarp, whose
  gripper contact response is still being tuned for this robot. Pass ``physics=newton_mjwarp``
  to select the previous backend.


20.1.1 (2026-09-08)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Unified rough-velocity task inputs across physics backends by removing MJWarp-only actuator armatures,
  using 5,000 G1 training iterations for every backend, and representing shared base-COM randomization as a
  plain event. Downstream configurations that require the former backend-specific behavior should set it
  explicitly.

Fixed
^^^^^

* Fixed preset-based ``--agent`` auto-selection being skipped for every entrypoint that registers
  ``--agent`` with a non-``None`` default (``rsl_rl``, ``rl_games`` and ``sb3``). The selection guard
  could not tell a default-supplied value from a user-typed one, so ``presets=resnet18`` and
  ``presets=theia_tiny`` on ``Isaac-Cartpole-Camera`` kept the raw-camera entry point and the runner
  failed to construct. An explicitly typed ``--agent`` still wins over auto-selection.
* Fixed surface-gripper stack and place observations returning a quadratic environment batch due to unintended
  broadcasting.
* Fixed native keyboard, gamepad, and SpaceMouse teleoperation for ``Isaac-Reach-Franka`` with the
  ``diffik`` and ``newton_ik`` presets by disabling the unsupported gripper command.
* Fixed surface-gripper stack tasks to select CPU simulation by default and reject unsupported GPU overrides before
  simulator initialization. Task-defined simulation devices are now preserved by :func:`parse_env_cfg` when no
  explicit device override is provided.


20.1.0 (2026-09-06)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added fixed-tendon actuation to the Shadow Hand tasks. The hand's twenty motors drive sixteen
  joints and four tendons, so each manager-based task pairs a joint action term with a fixed-tendon
  action term -- one pair per hand, so handover carries two -- and the direct tasks apply the joint
  and tendon halves of the action in turn. Without the tendon term the eight joints coupled by a
  tendon took no command at all.

Changed
^^^^^^^

* Changed the Shadow Hand reorientation and handover goal commands to sample orientations uniformly
  over SO(3) with :func:`~isaaclab.utils.math.random_orientation`, replacing two independent
  rotations about the x- and y-axes. ``ReorientCommandCfg`` and ``HandoverCommandCfg`` moved to
  ``commands_cfg.py`` modules in their ``mdp`` packages; both remain importable from ``mdp``.

* Changed ``Metrics/success_rate`` for the Shadow Hand handover task to report whether the object is
  at the goal when the episode ends. It previously latched as soon as the object first came within
  the success distance, so an object swung through the goal scored the same as one left resting
  there. Both the manager-based and direct environments were updated together. Reported success
  rates are lower than before for the same policy, and are not comparable with values recorded
  under the previous definition; re-evaluate any checkpoint whose success rate is being compared
  across this change.

* Reduced the default RSL-RL training length for the Shadow Hand tasks: reorientation from 10000 to
  3000 iterations and handover from 5000 to 3500. Success rate flattens well before the previous
  budgets, so a default run reaches the same success rate in roughly a third of the wall time. Pass
  ``agent.max_iterations=<n>`` to train longer.

Fixed
^^^^^

* Fixed the Shadow Hand reorientation task spawning the hand in an orientation that left the palm
  facing sideways on the current asset, so the object could not be held.

* Fixed the Shadow Hand reorientation and handover tasks diverging on PhysX. Twenty-four joints
  under finger-object contact need more solver iterations than the default budget provides, and
  training ended with non-finite observations. The hand's configuration sets them again for both
  engines; Newton ignores them.


20.0.1 (2026-09-05)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added an ``overrides`` argument to :func:`~isaaclab_tasks.utils.parse_env_cfg` for applying Hydra-style
  ``key=value`` overrides (e.g. ``physics=isaacsim_physx``) to a task's registered configuration from standalone
  scripts that do not use the full Hydra CLI. The ``run_cartpole_rl_env.py`` tutorial now forwards unrecognized
  command-line arguments this way, which is required to select the PhysX backend for the OVD Recorder.

Fixed
^^^^^

* Fixed the Cartpole camera tasks crashing at the first training step with
  ``RuntimeError: Input type (unsigned char) and bias type (float) should be the same`` when the
  ``semantic_segmentation`` preset was selected. Both the manager-based observation term and the
  direct environment normalized only RGB-like and depth output, so segmentation reached the feature
  extractor as an integer tensor. Segmentation is now routed through
  :func:`isaaclab.utils.images.normalize_camera_image`, which keys on the tensor dtype and therefore
  handles both colorized (``uint8`` RGBA) and non-colorized (``int32`` label ids) output.
* Fixed ``test_manipulation_env_determinism`` asserting bit-reproducible rewards without requesting
  a determinism guarantee. Newton defaults to ``wp.DeterministicMode.NOT_GUARANTEED``, under which
  Warp's atomics may accumulate in any order, so the test failed intermittently depending on GPU
  scheduling. It now passes ``deterministic_mode="run_to_run"``, as the Newton cartpole cases
  already did.
* Fixed :func:`~isaaclab_tasks.utils.parse_env_cfg` silently misinterpreting a bare ``overrides`` string as a
  sequence of single-character overrides (a plain string is itself a ``Sequence[str]``). Passing a bare string now
  raises a clear ``TypeError`` instructing the caller to wrap it in a list or tuple.
* Extended the Hydra-style ``overrides`` forwarding added for the OVD Recorder fix to every standalone script that
  calls :func:`~isaaclab_tasks.utils.parse_env_cfg`, so ``physics=``/``renderer=``/``presets=`` selectors work
  consistently across all of them, not just the ``run_cartpole_rl_env.py`` tutorial.


20.0.0 (2026-09-03)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the contributed ``IsaacContrib-Multitask-Manipulation`` manager-based task for training one policy across heterogeneous
  OpenArm lift, Franka cabinet, and UR10 reach environments using selection-aware physics-view indexing, including
  task-specific Gaussian policy and value heads, task-wise PPO advantage normalization, bounded cabinet joint targets,
  cabinet state-safety resets, task-balanced OpenArm reward scaling, and playback visualization with shortened
  evaluation horizons and task-appropriate command markers.

Changed
^^^^^^^

* **Breaking:** Updated the SO-101 keyboard and stack tasks to default to Newton MJWarp and the USD's SysID
  ``physics`` variant. Explicit PhysX presets select the USD's ``physx`` variant. The tasks otherwise use the
  canonical asset's authored colliders, neutral root pose, and operational joint pose. Existing keyboard checkpoints
  trained with the previous converted asset are not compatible with the new asset and must be retrained; use the
  previous Isaac Lab revision and asset to replay those checkpoints.

Removed
^^^^^^^

* **Breaking:** Removed the ``ovphysx`` physics, deformable, scene, event, and curriculum presets
  from ``Isaac-Lift-Soft-Franka``, ``Isaac-Lift-Cloth-Franka``, and their camera variants because
  OVPhysX currently produces incorrect deformable behavior for these tasks. Existing commands using
  ``physics=ovphysx`` or ``presets=ovphysx`` must use ``physics=isaacsim_physx``, or drop the
  override to use the default ``newton_mjwarp_vbd_proxy``. As a result, ``physics=physx`` now always
  resolves to Isaac Sim PhysX for these tasks instead of selecting OVPhysX when Isaac Sim is absent.

Fixed
^^^^^

* Fixed the Newton MJWarp SO-101 stack tasks failing with multiple environments when resolving USD-authored actuator
  parameters.
* Fixed stack environments exhausting GPU memory with their inherited default environment count by defaulting the
  shared stack environment configurations to one environment. Use ``--num_envs`` to configure a larger batch.


19.1.1 (2026-08-31)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the ``IsaacContrib-PickPlace-GR1T2-Abs`` Kit replay viewport opening behind the robot by
  restoring the beta2 front-diagonal camera pose.


19.1.0 (2026-08-30)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Made ``IsaacContrib-Franka-Pour`` configure its initial particle lattice by
  source-cup fill height independently of the reset-state artifact.
* Replaced the receiver's rigid-only mesh collider with an analytic box while
  retaining its hollow mesh for MPM particle collisions.
* Expressed the reference 735-particle lattice with the same 15 mm voxel as the
  MPM solver and three particles per cell along each axis.
* **Breaking:** Stored the Franka Pour robot identity relative to
  ``ISAACLAB_NUCLEUS_DIR`` instead of as a staging URL. Regenerate custom reset
  datasets created with the previous contract.

Fixed
^^^^^

* Matched particle-count and sparse-grid capacity calculations to the MPM
  spawner's per-axis ceiling behavior.
* Stabilized the taller default particle payload with two MPM entry substeps
  and particle-backed automatic warm starting, and increased the proxy mass
  scale to prevent unphysical rigid-cup recoil.


19.0.1 (2026-08-26)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``test_rendering_franka_cable_partition_visibility``, which moves the cable 0.7 m past its
  spawn extent under Isaac RTX scene partitioning and asserts it still renders. The existing AOV
  tests capture a settled cable, so they never leave the bounding box Kit RTX computes at spawn.

Fixed
^^^^^

* Fixed the cable disappearing from camera images in ``Isaac-Lift-Cable-Franka`` and
  ``Isaac-Lift-Cable-Franka-Camera`` when Isaac RTX per-environment scene partitioning is enabled.
  Kit RTX never refreshes the bounding box of an animated ``UsdGeom.BasisCurves`` prim (OMPE-105749),
  so the partition was sized from the cable's spawn extent and culled the cable once it deformed
  outside it -- measured on Kit 110.1.2, the cable vanished at 0.6 m of displacement. Added the
  ``partition_bounds_marker_min`` and ``partition_bounds_marker_max`` scene entries, two 1 mm static
  visual cubes at diagonally opposite corners of the workspace, which pin the partition bounds to the
  full workspace volume; cable visibility then matches an unpartitioned render exactly. The markers
  carry no colliders and do not participate in physics, and ``Isaac-Lift-Cable-Franka-Camera``
  drops them when its camera renderer has ``enable_scene_partitioning`` off.
* Re-enabled base center-of-mass randomization for Newton MJWarp velocity environments.


19.0.0 (2026-08-25)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Made task composition the sole owner of preset replacement. Runtime task code now
  requires concrete camera, renderer, and physics configurations; use
  :func:`isaaclab_tasks.utils.resolve_task_config` or :func:`isaaclab_tasks.utils.parse_env_cfg`
  instead of passing a raw registered configuration class to an environment.
* Added explicit programmatic ``overrides`` to :func:`isaaclab_tasks.utils.resolve_task_config` so
  tools and tests can use the same composition path without modifying :data:`sys.argv`.
* Extended Core Lift and Reorient task episodes to 12 seconds and their pose-command resampling range to 4--6 seconds.


18.0.0 (2026-08-24)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Changed Newton MJWarp velocity environments to use two physics substeps from their
  shared family configuration. Robot-specific velocity configs no longer override the substep count.


17.1.0 (2026-08-21)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added OVPhysX presets for the Franka soft-body and cloth lift tasks, including their camera
  variants.

Fixed
^^^^^

* Reduced the default number of parallel environments for GearAssembly tasks to 1024 so recurrent PPO training fits on development GPUs. Use ``--num_envs`` to select a different batch size.
* Enabled the gravity curriculum for Kuka-Allegro tasks using the OvPhysX backend.


17.0.0 (2026-08-20)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* :obj:`Isaac-Cartpole-Camera-Direct` now derives policy observation height and width
  from :attr:`tiled_camera` at environment initialization. Overriding
  ``env.tiled_camera.width`` / ``height`` no longer requires a matching
  ``env.observation_space`` rewrite; channel count still comes from the selected preset.
* Changed the Unitree Go2 velocity tasks to execute their DC motor actuators
  through the backend-native path by default
  (:attr:`~isaaclab.sim.SimulationCfg.use_newton_actuators` is now ``True``).
  Set ``env.sim.use_newton_actuators=false`` to restore Isaac Lab-side actuator
  execution.
* **Breaking:** Renamed the multi-agent pendulum task from
  ``Isaac-Pendulum-Direct`` to ``Isaac-Pendulum-MARL-Direct``. Update task
  selections and imports to use :class:`~isaaclab_tasks.core.pendulum.PendulumMARLEnv`
  and :class:`~isaaclab_tasks.core.pendulum.PendulumMARLEnvCfg`.
* Changed ``Isaac-Pendulum-MARL-Direct`` to give both agents a shared team
  reward aligned with upright balancing, including a bonus when both links
  enter the success cone. Retrain policies created with the previous split
  per-agent rewards.
* Changed ``Isaac-Pendulum-MARL-Direct`` to default to ``newton_mjwarp`` and
  support the ``newton_kamino`` and ``ovphysx`` physics backends. Select the
  previous Isaac Sim PhysX default with ``physics=isaacsim_physx``.
* Changed ``Isaac-Pendulum-MARL-Direct`` to use ``0.05 kg m^2`` of armature
  on the lower pendulum joint, aligning its full-scale ``50 N m`` response
  between PhysX and MJWarp. Retrain policies created without the armature.

Fixed
^^^^^

* Fixed reorientation, handover, and lift task-marker instances appearing
  across environment scene partitions.
* Used the selected tiled-camera preset when deriving Cartpole camera observation dimensions, restoring direct construction and sensor video recording.
* Fixed ``physics=`` selectors rejecting physics presets that bundle a complete simulation configuration.
* :func:`~isaaclab_tasks.utils.setup_preset_cli` now automatically resolves the
  correct agent entry point from ``agent_preset_compatibility`` when a preset token
  (e.g. ``presets=box_discrete``) is active and no explicit ``--agent`` flag is
  given. Previously, skrl training on tasks with multiple space presets (such as
  ``IsaacContrib-Cartpole-Showcase-Direct``) always loaded the default
  ``skrl_cfg_entry_point`` regardless of the active preset, causing a shape mismatch
  crash when a non-box action space was selected.
* Fixed the Digit velocity and loco-manipulation tasks declaring a ``newton_mjwarp``
  preset they cannot run. ``LocomotionVelocityRoughEnvCfg`` declares ``events.base_com``
  with a ``newton_mjwarp`` branch that disables the center-of-mass randomization, since
  Newton does not support it. Digit is PhysX-only, so that branch named no reachable
  backend and surfaced as a standalone ``presets=newton_mjwarp`` token that stripped the
  randomization from a PhysX run. The preset is now collapsed to its default on Digit.
  ``IsaacContrib-Velocity-Flat-Digit``, ``IsaacContrib-Velocity-Rough-Digit`` and
  ``IsaacContrib-Tracking-LocoManip-Digit`` no longer accept ``presets=newton_mjwarp``;
  it was never a backend switch on those tasks, and passing it only removed a
  randomization. Velocity tasks that do offer Newton are unchanged.
* Fixed Shadow Hand reorientation scene setup to author only the prototype environment before
  backend replication while preserving ``{ENV_REGEX_NS}`` for runtime views.


16.5.1 (2026-08-19)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Made ``IsaacContrib-Franka-Pour`` download its canonical reset artifact from
  the standard Isaac Lab asset root.


16.5.0 (2026-08-18)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``physics=isaacsim_physx`` to ``Isaac-Cartpole`` and
  ``Isaac-Cartpole-Camera`` to force the Isaac Sim PhysX backend;
  ``physics=physx`` continues to select the PhysX-family backend automatically.
* Added manager-based counterparts for the Shadow handover and Shadow camera
  reorientation tasks, completing the manager coverage of the dexterous task
  families.
* Added a Direct-versus-manager value-parity check for the handover task,
  alongside the reorientation one.

Changed
^^^^^^^

* **Breaking:** Changed :class:`~isaaclab_tasks.utils.presets.MultiBackendRendererCfg` to use the Newton renderer
  by default. Select ``renderer=isaacsim_rtx`` to continue using the Isaac RTX renderer.
  Contributed teleoperation and Galbot Stack cameras retain their explicit Isaac RTX defaults.
* Changed the manager-based Shadow camera task to run on the Kit PhysX backend by
  default, since only the Isaac RTX tiled camera renders the default modalities.
  Select Newton with ``physics=newton_mjwarp`` for the state-only observation
  groups.
* Changed the handover reward to a plain reward term, moving success and
  goal-distance bookkeeping to
  :class:`~isaaclab_tasks.core.handover.mdp.commands.HandoverCommand`.
* Changed the reorientation action configuration to name its term through a
  module path, so loading a task configuration no longer imports the USD
  bindings.

Removed
^^^^^^^

* Removed the ``Isaac-Reorient-Cube-Shadow-Camera-Play`` and
  ``Isaac-Reorient-Cube-Shadow-Camera-Direct-Play`` tasks. Use the training task
  with ``--play`` instead; playback settings now live in
  :meth:`~isaaclab.envs.ManagerBasedRLEnvCfg.play_mode`.

Fixed
^^^^^

* Fixed the Newton Shadow Hand handover configuration to avoid targeting
  distal ``J0`` joints that are absent from the current Newton asset.
* Fixed ``physics=isaacsim_physx`` for Shadow Hand handover to select the
  PhysX hand and object assets together with the PhysX scene.
* Fixed the G1 Newton agent preset to use its intended 5,000-iteration
  training schedule.
* Fixed Newton training instability for ``Isaac-Velocity-Rough-G1`` by
  increasing the MJWarp constraint capacity.
* Fixed the Shadow camera feature-extractor observation term ignoring its
  declared ``feature_extractor_cfg`` parameter.


16.4.0 (2026-08-16)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Changed the Cartpole task family to use Newton MJWarp and the Newton renderer by default.
  Pass explicit physics and renderer presets to retain an Isaac Sim PhysX configuration.


16.3.0 (2026-08-15)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the Franka soft-body task configurations to use the core
  :class:`~isaaclab_newton.physics.VBDSolverCfg` and
  :attr:`~isaaclab_newton.physics.NewtonCfg.soft_contact_cfg`.
* **Breaking:** Changed the Ant, Humanoid, and Velocity task families to use
  Newton MJWarp by default. Pass an explicit physics preset to retain Isaac Sim PhysX.
* **Breaking:** Changed the Cabinet and Lift task families to use Newton MJWarp
  by default. Pass an explicit physics preset to retain Isaac Sim PhysX.

Fixed
^^^^^

* Fixed ``IsaacContrib-Factory-Franka`` startup with segment-safe environment prim-path expressions.


16.2.0 (2026-08-14)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the ``Isaac-Lift-Cable-Franka`` and ``Isaac-Lift-Cable-Franka-Camera`` tasks for lifting
  a 12-segment cable by its middle segment with the Franka robot.

* Added nearest-segment reaching and average-height lifting rewards for cable tasks.
* Added Newton MPM Franka pouring and UR10 particle-pushing reinforcement
  learning tasks with reset-safe particle randomization and rigid-particle
  coupling. The pouring task uses compact current-state observations and an
  outcome-aware reset curriculum.
* Added bounded sparse MPM configurations with CUDA graph capture and
  fixed-payload resets for both tasks.
* Added a compact one-file generator for reproducible Franka pouring reset
  artifacts.
* Added randomized pile shape and table placement, paired collision-screened
  robot starts, and a weighted reset mixture to the UR10
  particle-pushing task. Every level keeps the same single-pile, single-sweep
  objective.
* Added an opt-in Newton GL visualization of the particle-pushing policy
  heightmap.
* Added the ``IsaacContrib-Keyboard-SO101`` task with procedural keyboards and PhysX and Newton support.
* Added :func:`~isaaclab_tasks.core.lift.mdp.utils.env_instance_rows`, mapping each environment to the
  instance rows of an asset that has several roots per environment.
* Added the ``IsaacContrib-Factory-Franka`` contact-rich assembly task under
  :mod:`isaaclab_tasks.contrib.nist`, covering 12 NIST taskboard variants for
  nut threading, gear meshing, and round or rectangular insertion with a Franka Panda,
  supporting ``isaacsim_physx``, automatic ``physx``, and ``newton_mjwarp`` physics presets.

Changed
^^^^^^^

* Simplified Franka Pour artifacts and runtime validation around the one-file
  generator. Regenerate legacy calibrated artifacts with
  ``scripts/tools/generate_franka_pour_reset_dataset.py`` and pin the printed
  digest when an exact artifact is required.
* Loaded the Franka Pour robot and cups from the standard Isaac Lab Nucleus asset root,
  while retaining their environment variables for local overrides.
* Resolved the default Franka Pour reset artifact relative to the repository
  root and included the generator command in missing-artifact errors.
* Changed :func:`~isaaclab_tasks.core.lift.mdp.utils.get_reset_state` and
  :func:`~isaaclab_tasks.core.lift.mdp.utils.set_reset_state` to cover every instance an asset has in an
  environment instead of reading and writing the instance row that matches the environment id, which
  addressed the wrong instances for assets partitioned into several roots per environment. Serialized
  states are unchanged for assets with one instance per environment; for partitioned assets each slice
  now repeats per instance, so states captured before this change cannot be restored with it.
* Changed prim path expressions to spell a single path segment ``[^/]`` rather than ``.``, so each
  pattern selects what it selected before now that ``.`` matches ``/`` in
  :func:`~isaaclab.sim.utils.find_matching_prims`.
* **Breaking:** Changed core tasks to use RSL-RL when ``--rl_library`` is omitted, except the multi-agent Pendulum task, which uses SKRL.
  Pass ``--rl_library`` explicitly to select a different RL library.

Fixed
^^^^^

* Checked every UR10 reset candidate for contact-buffer overflow and copied
  mutable Newton prototype geometry before offline IK and collision screening.


16.1.0 (2026-08-13)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``isaacsim_physx`` support to the Franka cloth lift tasks.

Changed
^^^^^^^

* Updated validated Kamino task presets to use
  :class:`~isaaclab_newton.physics.KaminoPADMMSolverCfg`. The Cartpole
  ``newton_kamino`` preset now uses Newton's collision pipeline instead of
  Kamino's internal collision detector.

Fixed
^^^^^

* Fixed success table visualization markers appearing at the world origin
  before the first environment step.


16.0.0 (2026-08-12)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added manager-based counterparts for the Shadow Hand cube reorientation task,
  ``Isaac-Reorient-Cube-Shadow`` and ``Isaac-Reorient-Cube-Shadow-Camera``, alongside the
  existing ``Isaac-Reorient-Cube-Allegro``.
* Added ``presets=asymmetric`` to ``Isaac-Reorient-Cube-Shadow``, which swaps the
  full-state actor for a reduced actor paired with a privileged critic and selects the
  matching ``rsl_rl`` observation groups.
* Added ``presets=randomized`` to the Allegro and Shadow manager tasks, which adds the
  domain-randomization events to the per-episode reset.
* Added Newton and OvPhysX presets to the manager-based reorientation environments,
  selectable with ``physics=``.

Changed
^^^^^^^

* **Breaking:** Moved the OpenAI Shadow Hand reorientation variants to the contributed
  tasks. Replace ``Isaac-Reorient-Cube-Shadow-OpenAI-FF-Direct`` with
  ``IsaacContrib-Reorient-Cube-Shadow-OpenAI-FF-Direct`` and
  ``Isaac-Reorient-Cube-Shadow-OpenAI-LSTM-Direct`` with
  ``IsaacContrib-Reorient-Cube-Shadow-OpenAI-LSTM-Direct``. The paper's
  training regime -- 20 Hz control, action and observation noise, and an episode budget
  spent per goal -- does not generalize, so it no longer ships in the core task.
* **Breaking:** Moved the Shadow Hand camera benchmark task to the contributed tasks as
  ``IsaacContrib-Reorient-Cube-Shadow-Camera-Benchmark-Direct``. The released
  ``Isaac-Reorient-Cube-Shadow-Camera-Benchmark-Direct`` identifier no longer resolves.
* **Breaking:** Changed ``Metrics/success_rate`` on the Direct reorientation tasks to the
  per-attempt success rate the manager-based tasks already report, ``goals reached /
  goals presented``. The Direct tasks previously reported a per-episode success bit, so the
  same metric name meant different things in the two workflows and their curves could not
  be compared. Direct curves from earlier runs are not comparable. Removed the
  ``success_count_threshold`` configuration field, which no longer has an effect.
* **Breaking:** Changed domain randomization to be opt-in through ``presets=randomized``
  on the Allegro and Shadow manager tasks, matching each task's Direct counterpart.
* **Breaking:** Changed the manager-based Allegro environment to match the Direct
  observation, action, reset and termination contracts, and to use the same agent
  configurations. The observation space changes size, so existing manager checkpoints must
  be retrained. ``rl_games_manager_ppo_cfg.yaml`` and ``skrl_manager_ppo_cfg.yaml`` are
  gone; use ``rl_games_ppo_cfg.yaml`` and ``skrl_ppo_cfg.yaml``.
* **Breaking:** Replaced the per-backend in-hand cube preset with one configuration per
  hand. Newton spawned a 54 mm articulation at ``z=0.535``; both backends now share the
  PhysX rigid body, a 60 mm cube at ``z=0.6``. Newton checkpoints must be retrained, and
  code resolving the object through :class:`~isaaclab.assets.Articulation` must use
  :class:`~isaaclab.assets.RigidObject`.
* Renamed the reorientation ``rsl_rl`` runner configurations after the workflow they
  serve: ``AllegroCubePPORunnerCfg`` becomes ``AllegroHandManagerPPORunnerCfg`` and the
  former ``AllegroHandPPORunnerCfg`` becomes ``AllegroHandDirectPPORunnerCfg``.
  ``ShadowHandPPORunnerCfg`` is unchanged and still serves the Direct task;
  ``ShadowHandManagerPPORunnerCfg`` adds the ``presets=asymmetric`` selection.
* Renamed the per-robot scene constants to name what they hold: ``ROBOT_CFG`` becomes
  ``SHADOW_HAND_ROBOT_CFG`` or ``ALLEGRO_HAND_ROBOT_CFG``, and ``OBJECT_CFG`` becomes
  ``CUBE_CFG``.
* Renamed the manager-based Allegro configurations after the robot rather than the object,
  matching the Shadow counterparts: ``AllegroCubeEnvCfg`` and ``AllegroCubeSceneCfg`` become
  ``AllegroHandManagerEnvCfg`` and ``AllegroHandManagerSceneCfg``. The
  ``Isaac-Reorient-Cube-Allegro`` task identifier is unchanged.

Removed
^^^^^^^

* Removed per-robot ``play_mode()`` overrides from Cassie, G1, and H1 rough velocity
  environment configs. The base :meth:`~isaaclab_tasks.core.velocity.LocomotionVelocityRoughEnvCfg.play_mode`
  is now used directly without robot-specific command range overrides.
* Removed ``ReorientObjectEnvCfg``. The Shadow and Allegro manager tasks now share
  ``isaaclab_tasks.core.reorient.reorient_manager_env_cfg.ReorientManagerEnvBaseCfg``, which each hand
  specializes with its fingertip bodies, actuated joints, scene and control rate.
* Removed ``reorient_common``. Its constants are declared by the tasks that use them, and
  the in-hand offset and goal-marker position are per-robot fields on the Direct
  configurations.
* Removed the handover ``EventCfg``, which was never wired into ``HandoverEnvCfg.events``.
* Removed ``evaluate_reorient_success`` and ``reorient_reward`` from the reorientation
  ``mdp`` namespace. Neither is a manager MDP term; import them from
  ``isaaclab_tasks.core.reorient.mdp.rewards`` instead.
* Removed ``random_xy_rotation``. The manager reset uses the framework's
  :func:`~isaaclab.envs.mdp.reset_root_state_with_random_orientation`, leaving the helper
  without callers; the Direct and hand-over tasks compose their rotations with
  ``randomize_rotation`` directly.
* Removed the ``clone_in_fabric`` settings from the reorientation scenes. The flag no
  longer reaches the replicator, so the value had no effect.

Fixed
^^^^^

* Fixed the manager-based reorientation tasks not reporting ``Metrics/success_rate``.
* Fixed ``Isaac-Reach-Franka-OSC`` instability on Newton MJWarp by enforcing the
  Franka asset's authored arm effort limits in the actuator model.


15.0.1 (2026-08-11)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the ``IsaacContrib-Stack-Cube-SO101-Joint-Teleop-v0`` environment not resetting after a
  successful cube stack. The success termination used a 100 µrad gripper-open tolerance
  (``atol=0.0001``) that the follower cannot reach when the leader arm's raw encoder angle does
  not exactly match ``SO101_GRIPPER_OPEN`` due to calibration offsets or joint soft-limit ceilings.
  The tolerance is now set to ``gripper_threshold`` (0.2 rad) in the joint-teleop env, consistent
  with the threshold used elsewhere to classify the gripper as open vs. closed.


15.0.0 (2026-08-09)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a deformable COM pose command, dense deformable rewards with success logging, a gravity
  curriculum, and ``joint`` and ``ik`` action presets to the Franka soft-beam and cloth lift tasks.

Changed
^^^^^^^

* **Breaking:** Changed the default action space to relative joint-position control. Use
  ``presets=ik`` for task-space inverse-kinematics control; integrations using the cloth
  environments' previous absolute joint targets must update their actions.
* **Breaking:** Changed the non-camera ``rsl_rl`` experiment name from ``franka_deformable`` to
  ``franka_soft``. Update log and checkpoint paths that refer to ``logs/rsl_rl/franka_deformable``.
* Re-tuned the robot, scenes, contact handling, control rate, and ``rsl_rl`` configuration for
  gravity-based training.

Removed
^^^^^^^

* **Breaking:** Removed :func:`~isaaclab_tasks.core.lift.mdp.deformable_lifted`. Use
  :func:`~isaaclab_tasks.core.lift.mdp.deformable_lifting` and set the required ``std``.
* **Breaking:** Removed :func:`~isaaclab_tasks.core.lift.mdp.deformable_com_goal_distance`. Use
  :class:`~isaaclab_tasks.core.lift.mdp.DeformableComGoalDistance` and set the required
  ``success_threshold``.
* **Breaking:** Removed :func:`~isaaclab_tasks.core.lift.mdp.deformable_outside_table_bounds`. Use
  :func:`~isaaclab_tasks.core.lift.mdp.deformable_outside_bounds` and set the required ``z_bounds``.
* **Breaking:** Removed :func:`~isaaclab_tasks.core.lift.mdp.deformable_com_below_minimum`. Use
  :func:`~isaaclab_tasks.core.lift.mdp.deformable_outside_bounds` with appropriate ``z_bounds`` for
  workspace termination.
* **Breaking:** Removed the state-machine demo's video arguments. Use ``--num_steps`` to control
  the finite demo and an external capture workflow to record it.
* **Breaking:** Removed the unsupported ``ovphysx`` preset from the Franka soft-beam and cloth lift
  environments. Use ``isaacsim_physx`` for the soft-beam task or
  ``newton_mjwarp_vbd_proxy`` for either task.

Fixed
^^^^^

* Fixed velocity command visualization markers clipping through the torso of humanoid robots
  (H1, G1) by setting :attr:`~isaaclab.envs.mdp.commands.UniformVelocityCommandCfg.marker_pos_offset`
  in their respective rough environment configs.
* Fixed :func:`~isaaclab_tasks.utils.parse_cfg.get_checkpoint_path` raising a bare ``FileNotFoundError``
  when the log directory does not exist. It now raises the documented ``ValueError`` naming the directory
  and pattern, matching the behavior when the directory exists but holds no runs.


14.0.0 (2026-08-08)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added recorded ``robot_pov_cam`` policy observations to the GR1T2 pick-place and G1
  locomanipulation tasks for XR camera feedback.

Changed
^^^^^^^

* Removed ``viewer: ViewerCfg = ViewerCfg(...)`` from task environment configs following the
  removal of :class:`~isaaclab.envs.common.ViewerCfg`. Custom camera positions can be set via
  ``cfg.sim.visualizer_cfgs = [KitVisualizerCfg(eye=..., lookat=...)]``.

Removed
^^^^^^^

* **Breaking:** Removed the ``newton_kamino`` physics preset from
  :class:`~isaaclab_tasks.core.reach.reach_env_cfg.ReachPhysicsCfg`, so ``Isaac-Reach-Franka``,
  ``Isaac-Reach-Franka-OSC`` and ``Isaac-Reach-UR10`` no longer accept ``physics=newton_kamino``.
  Use ``physics=newton_mjwarp`` (the default) instead, or redeclare a task-local
  ``newton_kamino`` preset if the Kamino solver is needed.

Fixed
^^^^^

* Fixed the ExhaustPipe ``robot_pov_cam`` rotation after the WXYZ-to-XYZW quaternion migration.
* Fixed the GR1T2 and G1 XR cameras to follow their robot attachment points and restored
  the calibrated G1 camera view with viewer-start panel placement.
* Fixed Newton MJWarp locomotion training instability by tuning contact capacity and parameters, adjusting the
  ANYmal-D initial height, and terminating excessively fast bodies.


13.0.0 (2026-08-07)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added an ``ovphysx`` simulation preset to the direct and manager-based cabinet tasks.
* Added RSL-RL agent configurations for the contributed Franka cabinet absolute and relative
  inverse-kinematics tasks.
* Added ``Metrics/drawer_pos`` to manager-based cabinet tasks and changed the direct-workflow metric
  to report the furthest drawer position reached during the episode. The contributed OpenArm task
  now reports both ``Metrics/success_rate`` and ``Metrics/drawer_pos``.

Changed
^^^^^^^

* **Breaking:** Aligned the direct-workflow Franka cabinet environment with its manager-based twin,
  so ``Isaac-Open-Drawer-Franka-Direct`` and ``Isaac-Open-Drawer-Franka`` now define the same MDP.
  The direct action space changed from nine incremental joint-position commands to seven absolute
  arm commands and one binary gripper command. Its observation space changed from 23 to 31 values
  to match the manager observation terms and include the previous action. Existing direct-workflow
  checkpoints are not compatible with the new action and observation spaces.
* **Breaking:** Changed the robot-specific fields on
  :class:`~isaaclab_tasks.core.cabinet.cabinet_direct_env_cfg.CabinetDirectEnvCfg` to describe the
  arm and finger joints, end-effector and fingertip frames, and gripper commands required by the
  manager-equivalent MDP. Derived configurations must provide the new joint, frame, offset, and
  gripper-command fields used by their robot.
* **Breaking:** Changed :class:`~isaaclab_tasks.core.cabinet.mdp.rewards.open_drawer_bonus` to
  require ``success_threshold``. Configurations that use the term must now pass their drawer
  position threshold for episode success, for example ``success_threshold=0.30``.
* Changed :func:`~isaaclab_tasks.core.cabinet.mdp.rewards.align_grasp_around_handle` to return a
  float tensor instead of a bool tensor, matching the other reward terms.
* Changed the Lift multi-asset object and the Reorient dex cube to author
  ``convexHull`` on their collision properties. Both spawn tessellated mesh
  primitives with no approximation authored, which the Newton cloner used to hull
  implicitly; authoring it keeps their collision shapes unchanged now that the
  cloner leaves USD-authored approximations alone.

Removed
^^^^^^^

* Removed the Newton-specific event configuration from the manager-based cabinet task. It existed to
  skip :class:`~isaaclab.envs.mdp.events.randomize_rigid_body_material`, which Newton now implements,
  so both backends share one event configuration again. Newton previously ran without the elevated
  drawer-handle friction that PhysX received.
* **Breaking:** Removed ``isaaclab_tasks.core.cabinet.mdp.observations.rel_ee_object_distance``. It
  read ``env.scene["object"]``, which no cabinet scene defines, so any use raised ``KeyError``. Use
  :func:`~isaaclab_tasks.core.cabinet.mdp.observations.rel_ee_drawer_distance` for the vector to the
  drawer handle.

Fixed
^^^^^

* Fixed the manager-based cabinet task acting at a different rate on each physics backend. The
  backends now use backend-specific simulation timesteps and decimation values that preserve a
  60 Hz policy rate.
* Fixed the manager-based cabinet task feeding an unbounded raw action back to the policy. The
  ``last_action`` observation is now clipped to prevent the critic and policy from inflating each
  other until the value loss overflows.
* Fixed the direct and manager Franka cabinet workflows using different simulation settings, scene
  assets, actions, observations, rewards, terminations, resets, and episode timing. Both workflows
  now define the same MDP while retaining their respective environment frontends.
* Fixed the direct RSL-RL, RL Games, and SKRL configurations using different training behavior from
  their manager counterparts. Only their experiment names remain different.


12.0.0 (2026-08-05)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_tasks.core.locomotion.mdp.rewards.survival_success_rate` and registered it
  as a zero-weight reward term on the manager-based ant and humanoid tasks, so the
  ``Metrics/success_rate`` log is no longer emitted as a side effect of
  :class:`~isaaclab_tasks.core.locomotion.mdp.rewards.progress_reward`.
* Added a terminal ``terminating`` penalty to the manager-based ant and humanoid tasks, matching the
  death cost the direct environments already applied.

Changed
^^^^^^^

* Removed ``viewer: ViewerCfg = ViewerCfg(...)`` from task environment configs following the
  removal of :class:`~isaaclab.envs.common.ViewerCfg`. Custom camera positions can be set via
  ``cfg.sim.visualizer_cfgs = [KitVisualizerCfg(eye=..., lookat=...)]``.
* Refreshed the Newton Isaac RTX golden images for ``dexsuite_kuka_homo``
  (``simple_shading_diffuse_mdl``) and ``franka_cloth`` (``motion_vectors``). Camera render
  products are now released when an environment is torn down instead of when the camera is
  garbage collected, so each environment renders from its own render product rather than one
  left over from a previous environment.
* **Breaking:** Aligned the direct-workflow ant and humanoid environments with their manager-based
  twins, so ``Isaac-Ant-Direct``/``Isaac-Ant`` and ``Isaac-Humanoid-Direct``/``Isaac-Humanoid`` now
  define the same MDP and converge to the same reward. The direct environments gained feet joint
  wrench observations, reset joint randomization, and ``step_dt``-scaled rewards, and adopted the
  gear-weighted energy and joint-limit penalties. Existing direct-workflow checkpoints are not
  compatible: ``observation_space`` grew from 36 to 60 (ant) and from 75 to 87 (humanoid), and
  ``episode_length_s`` changed from 15.0 to 16.0.
* **Breaking:** Changed ``joint_gears`` on the ant and humanoid direct environment configurations
  from a backend-ordered list (or a ``{"physx": [...], "newton": [...]}`` dict) to a dict keyed by
  joint name expression. Migrate by replacing the ordered list with regex entries, e.g.
  ``joint_gears = [15, 15, 15, 15, 15, 15, 15, 15]`` becomes ``joint_gears = {".*": 15.0}``. The
  gears are now resolved by joint name, so a single table is correct for every physics backend.
* **Breaking:** Removed the unused ``contact_force_scale`` field from the ant and humanoid direct
  environment configurations, then reintroduced it as the scale applied to the new feet wrench
  observations.
* Changed the walk target used by the manager-based locomotion terms to be relative to each
  environment origin. Previously the target was an absolute world position shared by every
  environment, so robots in different environments aimed along slightly different directions.

Fixed
^^^^^

* Fixed the manager-based ant and humanoid tasks rejecting ``presets=ovphysx`` with
  ``Unknown preset(s): ovphysx``. Their physics preset configurations were missing the ``ovphysx``
  entry that the direct-workflow configurations already declared. The direct configurations now also
  set ``bounce_threshold_velocity=0.2`` on the Isaac Sim PhysX preset, matching the manager-based
  tasks instead of leaving the 0.5 default.
* Fixed the manager-based ant and humanoid tasks applying unbounded joint efforts, which drove the
  MJWarp solver to produce ``NaN`` articulation states and aborted humanoid training partway through
  a run. The joint effort action is now clipped at the gear magnitude, matching the clamp the direct
  environments already applied to their actions.
* Fixed :class:`~isaaclab_tasks.core.locomotion.humanoid.agents.rsl_rl_ppo_cfg.HumanoidDirectPPORunnerCfg`
  overriding the learning rate, target KL, and value loss coefficient of the manager-based humanoid
  runner config, so the two workflows trained at different rates despite sharing an MDP. It now
  inherits the algorithm settings and only overrides the experiment name, as the ant config does.
* Fixed :class:`~isaaclab_tasks.core.locomotion.mdp.rewards.progress_reward` computing the distance
  to the target without zeroing the vertical component on reset, which made the potential recorded
  at reset inconsistent with every subsequent step.
* Enabled the Franka absolute differential IK preset on Newton and OVPhysX with aligned command frames, stabilized joint corrections, and task-appropriate action regularization.
* Improved Franka Newton IK training convergence by reducing the rotational action scale.


11.0.0 (2026-08-04)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Merged the ``isaaclab_tasks.core.dexsuite`` package into
  :mod:`isaaclab_tasks.core.lift`, so the dexterous lift and reorient tasks share one package and
  MDP module. Task IDs and training behavior were unchanged, but environment configuration entry
  points moved and the ``Dexsuite`` class-name prefix was removed. For example,
  ``isaaclab_tasks.core.dexsuite.config.franka.dexsuite_franka_env_cfg:DexsuiteFrankaLiftEnvCfg``
  became ``isaaclab_tasks.core.lift.config.franka.franka_env_cfg:FrankaLiftEnvCfg``.
* **Breaking:** Moved the tutorial single-cube Franka lift task to :mod:`isaaclab_tasks.contrib.lift`.
  Use ``--task IsaacContrib-Lift-Cube-Franka`` instead of
  ``--task Isaac-Lift-Cube-Franka``. The rigid tutorial MDP terms moved with it; deformable
  Lift terms remain in :mod:`isaaclab_tasks.core.lift.mdp`.
* **Breaking:** Renamed the dexterous RSL-RL experiment directories from
  ``dexsuite_franka`` and ``dexsuite_kuka_allegro*`` to ``lift_franka`` and
  ``lift_kuka_allegro*``. Update existing checkpoint paths under ``logs/rsl_rl/dexsuite_*``.
* **Breaking:** Changed environments whose default physics preset was automatic
  ``physx`` to use concrete ``isaacsim_physx``. Environments with explicit
  backend defaults, including Newton, remain unchanged. Select
  ``physics=physx`` to retain automatic PhysX-family resolution between Isaac
  Sim PhysX and OvPhysX.

Fixed
^^^^^

* Fixed ineffective joint actuation in direct-workflow PhysX environments by filtering collisions between
  replicas on all simulation devices.


10.2.0 (2026-08-03)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_tasks.core.dexsuite.config.kuka_allegro.agents.models.SpatialSoftmaxCNNModel`,
  an RSL-RL actor whose convolutional feature map is reduced to per-channel keypoint coordinates
  rather than flattened. The latent stays at two numbers per channel whatever the feature-map size,
  which keeps higher input resolutions affordable and leaves room for a higher learning rate.
* Added :class:`~isaaclab_tasks.core.dexsuite.mdp.SuccessMonitorCfg` and its
  :class:`~isaaclab_tasks.core.dexsuite.mdp.SuccessMonitor` implementation, which draws banked
  reset states by measured success rate so episodes restart from the states the policy solves
  about half the time.
* Added :class:`~isaaclab_tasks.core.dexsuite.mdp.GraspTravelDistanceCfg` and
  :func:`~isaaclab_tasks.core.dexsuite.mdp.grasp_travel_distance`, a reset-bank diversity feature
  that spreads banked states over hand-to-object and object-to-goal distance.
* Added ``disable_observation_noise_terms`` to the dexsuite ADR curriculum config, which drops the
  noise-scheduling terms whose addresses no longer resolve when observation corruption is off.

Changed
^^^^^^^

* Changed the dexsuite camera presets to a spatial-softmax actor at a fixed learning rate.
  ``single_camera`` and ``duo_camera`` now reduce the convolutional feature map to per-channel
  keypoint coordinates
  (:class:`~isaaclab_tasks.core.dexsuite.config.kuka_allegro.agents.models.SpatialSoftmaxCNNModel`)
  and run with ``schedule="fixed"`` and ``learning_rate=7e-5``; the adaptive KL schedule does not
  converge for a camera actor. State-policy optimizer settings were unchanged.
* Changed the dexsuite camera observation normalization to fixed maps that no longer depend on the
  frame's own statistics. RGB is rescaled affinely to ``[-0.5, 0.5]`` and depth is squashed with a
  ``tanh`` transform over the same span, replacing per-frame mean subtraction. Pixel values are now
  comparable across frames and depth keeps an absolute-distance reference.
* Changed the dexsuite tracking rewards used by the shipped tasks to
  :class:`~isaaclab_tasks.core.dexsuite.mdp.position_command_progress` and
  :class:`~isaaclab_tasks.core.dexsuite.mdp.orientation_command_progress`, which pay a fixed amount
  per increment of ground gained on the best error so far, so losing and regaining ground earns
  nothing.
* Reduced the default training iterations for the camera-based Shadow Hand
  cube reorientation task from ``50000`` to ``5000`` for the RSL-RL and
  RL-Games agents. Use ``--max_iterations 50000`` to retain the previous
  training schedule.

Deprecated
^^^^^^^^^^

* Deprecated ``position_command_error_tanh`` and ``orientation_command_error_tanh`` in favor of
  :class:`~isaaclab_tasks.core.dexsuite.mdp.position_command_progress` and
  :class:`~isaaclab_tasks.core.dexsuite.mdp.orientation_command_progress`. Swap the term and set
  ``min_improvement`` instead of ``std``.

Fixed
^^^^^

* Fixed the dexsuite progress rewards crediting against a stale reference after the tracked command
  resampled mid-episode. The baseline is now re-seeded whenever the command changes.


10.1.0 (2026-08-02)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the ``diffik_abs`` action preset to ``Isaac-Reach-Franka`` for 7D
  absolute-pose differential IK with ``physics=isaacsim_physx``.

Deprecated
^^^^^^^^^^

* Deprecated ``IsaacContrib-Reach-Franka-IK-Abs``. Use
  ``--task Isaac-Reach-Franka physics=isaacsim_physx presets=diffik_abs``.


10.0.0 (2026-08-01)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added RGB camera variants of the Franka deformable lift environments.
* Added the ``ovphysx`` physics preset to the Franka soft-body and cloth lift
  environments.

* Added rendering-correctness coverage for the OvPhysX Franka deformable
  environments.

Changed
^^^^^^^

* **Breaking:** Removed the ``newton_mjwarp_vbd`` preset from
  ``Isaac-Lift-Soft-Franka`` and ``Isaac-Lift-Cloth-Franka``. Both tasks now
  default to ``newton_mjwarp_vbd_proxy``, which uses proxy coupling. Select
  ``presets=newton_mjwarp_vbd_proxy`` explicitly, or import
  :mod:`isaaclab_contrib.custom_coupling.tasks` and use its
  ``IsaacContrib-Lift-Soft-Franka-Custom-Coupling`` task, which adds back a
  ``newton_mjwarp_vbd`` preset for the manual coupler.
* **Breaking:** Moved the Spot velocity environment from ``isaaclab_tasks.core``
  to ``isaaclab_tasks.contrib`` and renamed its task ID from
  ``Isaac-Velocity-Flat-Spot`` to ``IsaacContrib-Velocity-Flat-Spot``. Update
  Python imports and ``gym.make`` / ``--task`` arguments to use the contributed
  path and ID.
* Unified the locomotion velocity physics presets to expose automatic PhysX
  selection and the supported concrete PhysX and Newton backends.
* Tuned the Newton and PhysX solver settings for the locomotion velocity
  environments.

Fixed
^^^^^

* Fixed the OvPhysX Franka deformable presets to replicate every configured
  environment.


9.3.0 (2026-07-31)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a ``Metrics/success_rate`` metric to the fourbar-pole and DR-Legs (walk and hold-pose) tasks for unified success tracking in the benchmark tools.

Changed
^^^^^^^

* Changed task ``physics=physx`` presets to use explicit automatic PhysX
  configurations. Use ``physics=isaacsim_physx`` or, when exposed by the task,
  ``physics=ovphysx`` to force a concrete implementation.


9.2.0 (2026-07-29)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the ``ovphysx`` physics preset to the Kuka Allegro camera tasks and
  enabled OVPhysX rendering coverage for the Shadow Hand and Kuka Allegro
  camera tasks.
* Added ``joint_pos``, ``diffik``, and ``newton_ik`` action presets to ``Isaac-Reach-Franka``, with ``joint_pos`` as
  the default. Select the action independently from the ``isaacsim_physx``, ``ovphysx``, or ``newton_mjwarp``
  physics preset; ``diffik`` uses the same action configuration across backends, while ``newton_ik`` requires
  Newton.
* Added an RSL-RL training configuration and success metrics to the Shadow handover
  Direct task.
* Added OVPhysX physics presets to the handover and camera Direct environments.

Changed
^^^^^^^

* **Breaking:** Renamed the canonical Franka Reach configuration module from ``joint_pos_env_cfg`` to
  ``franka_reach_env_cfg`` and the OSC module from ``osc_env_cfg`` to ``franka_reach_osc_env_cfg``.
* **Breaking:** Removed ``Isaac-Reach-Franka-Newton-IK-Rel`` and
  ``Isaac-Reach-Franka-Newton-IK-Rel-v0``. Use
  ``Isaac-Reach-Franka presets=newton_mjwarp,newton_ik`` instead.
* **Breaking:** Removed ``IsaacContrib-Reach-Franka-IK-Rel``. Use
  ``Isaac-Reach-Franka physics=isaacsim_physx presets=diffik`` instead.
* Changed Reach to use one linear position term, one orientation term, a combined pose-success termination,
  and shared action-rate, action-magnitude, and arm-velocity penalties. To retain the previous MDP, restore
  ``end_effector_position_tracking_fine_grained`` and remove the success reward, success termination, and
  action-magnitude term.
* Changed Reach to use a common static table across physics backends and the MuJoCo Menagerie Franka, with
  angular-drive gains and solver velocity limits normalized across backends. To retain the previous Franka, set
  ``scene.robot`` to ``FRANKA_PANDA_CFG``.
* Changed Reach to use a 120 Hz simulation rate with four control-decimation steps. The Newton MJWarp preset
  uses two solver substeps and a data-update interval of two. To retain the previous timing, use a 60 Hz
  simulation rate, two control-decimation steps, and one Newton solver substep.
* Changed Franka Reach IK controllers to scale translation by ``0.05`` m and rotation by ``0.5`` rad, while
  retaining the joint-position controller's ``0.5`` rad scale. To retain the previous IK scale, set all six
  task-space coordinates to ``0.5``.
* Changed the automate and factory environments to apply the armature inertia offset through
  :meth:`~isaaclab.assets.Articulation.set_inertias_index` instead of the raw tensor view, so
  :attr:`~isaaclab.assets.ArticulationData.body_inertia` stays coherent.
* Changed the default physics backend of the Shadow handover Direct task from PhysX to
  Newton (MJWarp). Pass ``physics=physx`` for the previous backend.

Fixed
^^^^^

* Fixed the Forge environment's force-sensor body index to resolve against
  :attr:`~isaaclab.assets.Articulation.backend_body_names`, since it indexes the
  backend-order ``root_view.get_link_incoming_joint_force()`` array. With a
  non-identity :attr:`~isaaclab.assets.ArticulationCfg.body_ordering`, the previous
  public-order index silently read another link's wrench.
* Fixed handover construction on Newton, which raised ``No joints found for actuator
  group``.
* Fixed the Shadow hand root orientation on Newton, which left both palms rotated
  90 degrees.
* Fixed the handover goal orientation, which was initialized to a 180-degree rotation
  instead of identity.


9.1.2 (2026-07-28)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added golden render tests for the Shadow Hand environment with a configurable camera
  background colour (``test_rendering_shadow_hand_yellow_bg.py`` for kit-based renderers,
  ``test_rendering_shadow_hand_yellow_bg_kitless.py`` for OVRTX). Tests cover
  PhysX + Isaac RTX, Newton + Isaac RTX, PhysX + Newton renderer, and Newton + OVRTX
  renderer combinations.


9.1.1 (2026-07-26)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed Cartpole, Ant, Humanoid, and Cabinet direct task ``physics=physx``
  presets to use automatic PhysX-family selection. Use
  ``physics=isaacsim_physx`` to force Isaac Sim PhysX.


9.1.0 (2026-07-25)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Updated rendering test utilities and task configurations to use the renamed
  ``"instance_segmentation"`` data type (previously ``"instance_segmentation_fast"``).
  Renamed ``maybe_validate_instance_segmentation_fast`` to
  ``maybe_validate_instance_segmentation`` in ``rendering_test_utils``.


9.0.0 (2026-07-24)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the Franka Panda configuration for the Dexsuite lift task, including a
  reset-validity stack that resamples initial states from a prefilled bank of
  collision-free poses and gripper closing-speed randomization for sim-to-sim transfer.
* Added PhysX support to the DR Legs hold-pose and walking environments.
* Added controller haptic feedback to the two G1 locomanipulation teleop example
  environments (``IsaacContrib-PickPlace-Locomanipulation-G1-Abs`` and
  ``IsaacContrib-PickPlace-FixedBaseUpperBodyIK-G1-Abs``). Each env now has per-hand
  finger ``ContactSensor`` s and a ``haptic_feedback`` config so the XR controller
  vibrates when the corresponding G1 hand applies force to an object.
* Added per-finger haptic glove feedback to the two GR1T2 pick-place teleop environments
  (``IsaacContrib-PickPlace-GR1T2-Abs`` and ``IsaacContrib-PickPlace-GR1T2-WaistEnabled-Abs``).
  Each hand has fingertip ``ContactSensor`` s filtered against the grasped object, so each glove
  finger vibrates in proportion to how tightly it grips the object.
* Added a ``play_mode`` argument to :func:`~isaaclab_tasks.utils.hydra.hydra_task_config`,
  :func:`~isaaclab_tasks.utils.hydra.resolve_task_config` and
  :func:`~isaaclab_tasks.utils.hydra.register_task` that applies the environment configuration's
  ``play_mode`` overrides after preset resolution.
* Added preset-to-agent compatibility to task-specific command help for
  :obj:`Isaac-Cartpole-Camera`,
  :obj:`IsaacContrib-Cartpole-Showcase-Direct`, and
  :obj:`IsaacContrib-Cartpole-Camera-Showcase-Direct`.
* Added behavioral-success metrics and threshold-independent episode-error
  diagnostics to the dexterous reorientation environments.
* Added the ``IsaacContrib-Stack-Cube-SO101-Joint-Teleop-v0`` environment, an
  SO-101 cube-stack task teleoperated by joint angles streamed from a physical
  SO-101 leader arm (through the IsaacTeleop ``so101_leader`` device) instead of
  an XR controller. It mirrors the leader's five arm joints and gripper directly
  onto the follower via an absolute joint-position action.

Changed
^^^^^^^

* **Breaking:** Removed ``ISAACLAB_TASKS_METADATA`` from :mod:`isaaclab_tasks`.
  This constant was populated from the now-deleted ``config/extension.toml`` Kit extension manifest.
* Updated ``panda_instanceable.usd`` Nucleus path to
  ``Robots/FrankaEmika/Legacy/panda_instanceable.usd`` in Franka cabinet task config.
* Moved the rigid-shape contact defaults in the ``lift_franka_soft`` presets
  from ``NewtonModelCfg.shape_material_ke/kd/mu`` to
  :class:`~isaaclab_newton.physics.NewtonShapeCfg` on
  ``NewtonCfg.default_shape_cfg``.

* Made the proxy-coupled MJWarp + VBD solver the default for the
  ``Isaac-Lift-Soft-Franka`` volume task, configured through named solver
  entries and an explicit rigid-to-soft proxy mapping.
* Changed the ``Isaac-Lift-Soft-Franka`` proxy-coupled preset to use full
  Newton body-label regexes, removing the need to wire the environment scene
  config into each physics preset alias.
* Changed the AutoMate contrib launchers (``run_w_id.py``, ``run_disassembly_w_id.py``) to invoke the
  unified ``scripts/reinforcement_learning/train.py`` and ``play.py`` entrypoints with
  ``--rl_library rl_games`` instead of the removed per-library scripts.
* Changed the Franka cabinet task configuration to the relocated
  ``Robots/FrankaEmika/Legacy/panda_instanceable.usd`` asset, following the asset
  reorganization on the Nucleus server.
* Changed the canonical DR Legs task IDs to ``IsaacContrib-DrLegs-HoldPose`` and
  ``IsaacContrib-DrLegs-Walk``, and removed the ``-v0`` suffix from the canonical Newton IK task IDs.
  Use the new task IDs in scripts and training commands; the old IDs remain available
  as deprecated aliases.
* Changed the default Cartpole camera resolution to 96 by 96 pixels and used the Newton renderer's default
  8 by 8 tile size. Set the camera resolution and Newton tile size explicitly to retain the previous values.
* Changed the rough-terrain velocity tasks to declare their height scanner and contact sensor with
  the backend-dispatching :class:`~isaaclab.sensors.RayCasterCfg` and
  :class:`~isaaclab.sensors.ContactSensorCfg`, which select the matching backend implementation
  automatically. This removes the per-task backend sensor presets.
* Changed rough-terrain velocity tasks to use
  :class:`~isaaclab_newton.sensors.NewtonRaycastSensor` for height scans with
  Newton physics. PhysX and OvPhysX presets continue to use
  :class:`~isaaclab.sensors.RayCaster`. No task configuration changes are required.
* **Breaking:** Moved the Digit velocity environments from ``isaaclab_tasks.core``
  to ``isaaclab_tasks.contrib`` and renamed their task IDs from
  ``Isaac-Velocity-{Flat,Rough}-Digit`` to
  ``IsaacContrib-Velocity-{Flat,Rough}-Digit``. Update Python imports and
  ``gym.make`` / ``--task`` arguments to use the contributed paths and IDs.
  Digit velocity and loco-manip environments now support only the ``physx``
  physics preset.
* Migrated the G1 loco-manipulation teleop environments to
  :class:`~isaaclab_teleop.ControllerHapticFeedbackCfg` (was ``HapticFeedbackCfg``) following the
  haptic-feedback config split. Behavior is unchanged.
* **Breaking:** Removed the ``*_PLAY`` environment configuration classes and the ``-Play`` gym task
  registrations. Play-mode overrides are now defined by overriding ``play_mode`` on the training
  environment configuration and are applied automatically by the play scripts. Use the training task
  id with ``play.py`` (a ``-Play`` id is redirected with a deprecation warning), and pass
  ``--train_env_cfg`` to play the training configuration as-is.

Deprecated
^^^^^^^^^^

* Deprecated ``Isaac-DrLegs-HoldPose-v0``, ``Isaac-DrLegs-Walk-v0``, and the
  ``-v0`` Newton IK task IDs in favor of their canonical replacements.

Removed
^^^^^^^

* Removed ``config/extension.toml`` Kit extension manifest. Inter-package dependencies are now
  declared via PEP 508 ``file:`` references in ``[project.dependencies]`` of ``pyproject.toml``.

Fixed
^^^^^

* Fixed task scene assets using expanded environment regular expressions
  instead of the canonical ``{ENV_REGEX_NS}/Leaf`` bindings.
* Fixed Reach and OpenArm Lift table configurations to share a literal
  environment-root binding and native-equal initial state.
* Fixed Franka Cabinet variants to declare their robot and end-effector frame
  in the scene configuration instead of mutating them after construction.
* Fixed the locomanipulation pick-place success termination and the stack
  lighting and texture randomization events to read static-asset poses and
  prims from their spawned configurations, since static scene assets no
  longer carry a runtime view in :class:`~isaaclab.scene.InteractiveScene`.
* Fixed dexterous hand resets that could initialize joints below their lower
  position limits. Reset joint positions now sample uniformly across the full
  joint range; previously the distribution was biased toward the lower half of
  the range.


8.1.9 (2026-07-14)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed gripper-object penetration in the SO-101 stack tasks: the moving jaw tunneled into
  grasped objects because the articulation position drive was resolved after the contacts.
  Added :class:`~isaaclab_tasks.contrib.stack.config.so101.stack_joint_pos_env_cfg.SO101StackPhysicsCfg`
  enabling ``solve_articulation_contact_last`` for these tasks.


8.1.8 (2026-07-11)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed preset-enabled command-line tools rejecting ``--help`` when required
  arguments were omitted.
* Fixed Cartpole camera ``newton_renderer`` presets to use tile dimensions
  compatible with the 100x100 camera resolution.


8.1.7 (2026-07-08)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Renamed the renderer presets ``ovrtx_renderer`` -> ``ovrtx`` and
  ``isaacsim_rtx_renderer`` -> ``isaacsim_rtx`` to drop the redundant
  ``_renderer`` suffix (the ``renderer=`` selector already names the category).
  The old ``ovrtx_renderer`` / ``isaacsim_rtx_renderer`` spellings still resolve
  as deprecated aliases and emit a :class:`FutureWarning`; migrate to the
  suffix-less names, which will become the only accepted form in a future
  release.

Deprecated
^^^^^^^^^^

* Deprecated the renderer preset names ``ovrtx_renderer`` and
  ``isaacsim_rtx_renderer`` in favor of ``ovrtx`` and ``isaacsim_rtx``.


8.1.6 (2026-07-07)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_tasks.core.fourbar_pole.fourbar_pole_manager_env_cfg.FourbarPoleSwingupEnvCfg`
  as the ``Isaac-Fourbar-Pole-Swingup`` Gym environment for four-bar pole swing-up with the Kamino solver.

Changed
^^^^^^^

* Changed the Disney DR Legs walk / hold-pose Kamino stepping to ``sim.dt = 1/150``
  with ``decimation = 3`` (previously ``0.004`` / ``5``). This keeps the 50 Hz control
  rate while reducing the number of Kamino solver calls per control step from 5 to 3,
  for roughly 1.6x faster simulation with equivalent task performance.
* Changed the ``newton_kamino`` presets of the velocity (A1, AnymalB, AnymalC, Go1, Go2,
  Cassie, G1, H1, Spot), cabinet, and shadow-hand reorient tasks to use the default
  single physics substep (removed the ``num_substeps=2`` override), and dropped the
  redundant explicit ``num_substeps`` overrides from the cartpole, ant, and reach Kamino
  presets.


8.1.5 (2026-07-06)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``motion_vectors`` to the rendering correctness test matrix for cartpole, shadow hand, and
  dexsuite kuka allegro lift environments.

Fixed
^^^^^

* Fixed flaky ``motion_vectors`` golden-image comparisons on PhysX backends (``physx`` and
  ``ovphysx``) by enabling enhanced determinism and per-iteration external forces on the PhysX
  solver, which otherwise produces run-to-run noisy velocities that this AOV encodes directly.


8.1.4 (2026-07-04)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``Isaac-DrLegs-HoldPose-v0`` and ``Isaac-DrLegs-Walk-v0`` Kamino closed-loop locomotion
  tasks via :class:`~isaaclab_tasks.contrib.dr_legs.hold_pose_env_cfg.DrLegsHoldPoseEnvCfg` and
  :class:`~isaaclab_tasks.contrib.dr_legs.walk_env_cfg.DrLegsWalkEnvCfg`.

* Added ``newton_kamino`` physics presets to core and contrib velocity, reach, cabinet, and Shadow
  Hand environment configurations.

Fixed
^^^^^

* Fixed reach task table spawn offset for Newton ``newton_mjwarp`` and ``newton_kamino`` presets.


8.1.3 (2026-07-03)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``instance_segmentation_fast`` and ``instance_id_segmentation_fast`` rendering test
  presets to the rendering test utilities for Cartpole, ShadowHand, and Dexsuite environments,
  covering both the OVRTX and Isaac RTX renderers. Because instance IDs are non-stable across
  runs, golden images are saved with full RGBA colors but comparison is restricted to the alpha
  channel only, which encodes the instance mask shape reliably. SSIM is also disabled for these
  data types; only the per-pixel L2 gate is used to decide pass/fail.
* Added the ``ovphysx`` physics preset to the manager-based Cartpole tasks.

Changed
^^^^^^^

* **Breaking:** Aligned the direct and manager-based Cartpole MDPs, including state observations, reset distributions,
  termination conditions, episode horizon, reward convention, camera frame stacking, and camera lighting. Retrain
  policies previously trained on the Cartpole tasks.

* Changed all Cartpole camera renderer variants to stack two frames by default, and reduced the RSL-RL camera CNN
  size while retaining reliable convergence.


8.1.2 (2026-07-01)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the Cartpole task lighting from :class:`~isaaclab.sim.DomeLightCfg` to
  :class:`~isaaclab.sim.DistantLightCfg` with unified light
  intensity (``CARTPOLE_DISTANT_LIGHT_INTENSITY = 2000.0``), color
  (``CARTPOLE_DISTANT_LIGHT_COLOR = (1.0, 1.0, 1.0)``), and orientation
  (``CARTPOLE_DISTANT_LIGHT_ORIENTATION``, -45° pitch and -45° yaw) across the direct, camera,
  and manager-based variants via shared constants in ``constants.py``. Updated lighting-dependent
  test golden images accordingly.


8.1.1 (2026-06-28)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Changed :class:`~isaaclab_tasks.core.dexsuite.dexsuite_env_cfg.DexsuiteReorientEnvCfg` to derive
  from :class:`~isaaclab.envs.ManagerBasedRLEnvCfg` instead of
  :class:`~isaaclab.envs.ManagerBasedEnvCfg`, so the RL-specific configuration fields are inherited
  rather than set ad hoc in ``__post_init__``.


8.1.0 (2026-06-27)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``Isaac-Stack-Cube-SO101-v0`` and ``Isaac-Stack-Cube-SO101-IK-Abs-v0`` cube-stacking
  environments for the SO-101 5-DOF arm. The IK-Abs variant uses absolute task-space
  differential inverse kinematics and is seated on the table.
* Generalized the cube-stack MDP gripper observations and terminations to support single-jaw
  grippers in addition to two-finger parallel grippers.
* Added XR teleoperation for ``Isaac-Stack-Cube-SO101-IK-Abs-v0`` via an IsaacTeleop retargeting
  pipeline built from the SO-101 retargeters in ``isaacteleop.retargeters``. Controller poses are
  rebased into the robot base frame upstream via
  :attr:`~isaaclab_teleop.IsaacTeleopCfg.target_frame_prim_path` (set to the seated, +90 deg-yawed
  base prim), so the retargeters work directly in the IK command frame. End-effector motion is
  clutch-rebased around the pose captured on engage: the clutch latches on the first running frame
  (the headset "Play") and seeds its home from a static reset-origin (the gripper's pose in the
  base frame at the seated init pose) so engaging with a steady controller does not move the arm,
  then keeps a running home so a mid-task re-clutch resumes from the last commanded pose. The
  gripper jaw tracks the controller trigger continuously (analog).

Changed
^^^^^^^

* **Breaking:** Reworked the ``Isaac-Stack-Cube-SO101-IK-Abs-v0`` teleop control to command the
  full end-effector SE3 pose. The arm action is now an 8-D
  ``[pos_x, pos_y, pos_z, quat_x, quat_y, quat_z, quat_w, gripper]`` (orientation xyzw),
  replacing the previous 6-D ``[pos_x, pos_y, pos_z, pitch, roll, gripper]``. A single
  full-pose differential IK (``SO101PoseIKController``, ``command_type="pose"``) now solves all
  **5** arm joints (``shoulder_pan``, ``shoulder_lift``, ``elbow_flex``, ``wrist_flex``,
  ``wrist_roll``) over a 6-row task: 3 linear rows track position exactly (weight 1) and 3
  orientation rows are soft-weighted by the core controller's ``orientation_weight`` (default
  ``0.5``). This replaces the reduced 4-row ``[x, y, z, pitch]`` IK over 4 joints plus a separate
  ``wrist_roll`` action. The manipulability-aware damped least squares
  (``ik_method="adaptive_dls"``) and null-space joint-limit avoidance are now provided by the core
  :class:`~isaaclab.controllers.DifferentialIKController`; ``SO101PoseIKController`` only adds the
  wrist-only orientation joint mask (restricting orientation to ``wrist_flex`` / ``wrist_roll`` so
  ``shoulder_pan`` stays position-only) on top.

  Migration: the controller / action classes were renamed
  ``SO101PositionPitchIK{Controller,ControllerCfg,Action,ActionCfg}`` ->
  ``SO101PoseIK{...}`` (modules ``position_pitch_ik_{controller,action}.py`` ->
  ``pose_ik_{controller,action}.py``), the cfg field ``pitch_task_weight`` ->
  ``orientation_weight``, and the ``wrist_roll_action`` term was removed (``wrist_roll`` is
  now solved by the IK). The SO-101 ``SO101WristRetargeter`` (and its ``SO101RollRetargeter``
  alias) was removed from ``isaacteleop.retargeters``; the clutch retargeter now drives the full
  pose with a fixed orientation calibration offset.
* Refactored the cube-stack scaffolding so the SO-101 config no longer depends on Franka. The
  cube setup, table/ground/robot semantics, end-effector frame builder, and reset events were
  promoted to the robot-neutral :class:`~isaaclab_tasks.contrib.stack.stack_env_cfg.StackEnvCfg`
  base, and the Franka and SO-101 joint-position configs are now override-only. The generic stack
  event functions moved to ``isaaclab_tasks.contrib.stack.mdp.stack_events`` (``franka_stack_events``
  re-exports them for backward compatibility), and ``randomize_joint_by_gaussian_offset`` now holds
  the gripper joints fixed by resolving them from the env's ``gripper_joint_names`` rather than
  assuming the last two joints are the gripper.


8.0.7 (2026-06-26)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``"normals"`` to the rendering correctness validation suite. The ``normals`` data type
  (float32 surface normal vectors in ``[-1, 1]``) is now included in
  :data:`~rendering_test_utils._DEFAULT_SENSOR_DATA_TYPES` for all RTX-based renderer
  combinations and as an explicit parameter for the Newton Warp renderer.

Changed
^^^^^^^

* Changed :class:`~isaaclab_tasks.utils.presets.MultiBackendRendererCfg` to
  expose automatic ``rtx`` selection through ``renderer=rtx``.


8.0.6 (2026-06-25)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added golden-image rendering tests for ``distance_to_camera`` and ``distance_to_image_plane``
  AOV types across the Cartpole, DexSuite Kuka, and Shadow Hand camera environments.
  Test-local subclasses of the relevant env and camera configs are used so the production
  task API remains unchanged.
* Added ``enable_scene_partition`` pytest fixture and enabled Isaac RTX per-environment scene
  partitioning in rendering correctness tests for cartpole and registered camera tasks as a
  temporary workaround.


8.0.5 (2026-06-24)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the camera-based Cartpole task failing to converge under Newton physics with the RTX
  ``depth``, ``albedo``, and ``simple_shading`` AOV observations. These AOVs bypass DLSS temporal
  accumulation, so the observation carried no temporal cue for the policy to infer velocity from
  (Newton's symplectic integrator has no implicit damping). The ``frame_stack`` default resolver
  now enables 2-frame stacking for these Newton + RTX AOVs, matching the existing Newton + Warp
  behavior; Newton + RTX ``rgb`` keeps single-frame observations as DLSS already supplies the cue.
  The resolver reads backend capability classmethods
  (:meth:`~isaaclab.physics.physics_manager.PhysicsManager.provides_implicit_damping`,
  :meth:`~isaaclab.renderers.base_renderer.BaseRenderer.provides_temporal_camera_data`) resolved
  from the configs, instead of hard-coding backend types in the task.


8.0.4 (2026-06-23)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added OVPhysX physics preset support to
  ``Isaac-Franka-Cabinet-Direct-v0``.

Changed
^^^^^^^

* Updated golden images for the ``dexsuite_kuka_hetero`` tests combining Newton
  physics with the IsaacSim RTX renderer, reflecting corrected USD prim
  population.


8.0.3 (2026-06-18)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``ovphysx`` preset to
  :class:`~isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg.LocomotionVelocityRoughEnvCfg.RoughPhysicsCfg`
  for use under the OVPhysX backend. ``RoughPhysicsCfg`` now exposes an
  ``ovphysx`` member so ``Isaac-Velocity-Rough-Anymal-D-v0`` selects the
  right physics + contact-sensor configuration when run with
  ``presets=ovphysx``.


8.0.2 (2026-06-17)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated golden images for the ``dexsuite_kuka_hetero`` Newton renderer tests (RGB and RGBA) to
  reflect corrected shape colors now that USD material colors are propagated before clone
  replication.


8.0.1 (2026-06-14)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Updated GR1T2 and G1-Inspire Pink IK task frame names to match URDFs generated by Isaac Sim's exporter.


8.0.0 (2026-06-13)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``Isaac-Reach-Franka-Newton-IK-Rel-v0`` for Newton-backed Franka reach IK.

Changed
^^^^^^^

* **Breaking:** Renamed all contributed environment IDs (under ``isaaclab_tasks.contrib``) to use the
  ``IsaacContrib-`` prefix instead of ``Isaac-`` and dropped the trailing ``-v0`` version suffix, so
  they follow the same naming convention as the refactored core tasks. The Python API
  (config classes, ``mdp`` modules, agent configs) is unchanged. Update ``gym.make`` / ``--task``
  calls accordingly, for example ``Isaac-Velocity-Rough-AnymalC-v0`` →
  ``IsaacContrib-Velocity-Rough-AnymalC`` and ``Isaac-Cartpole-Showcase-Direct`` →
  ``IsaacContrib-Cartpole-Showcase-Direct``.


7.0.0 (2026-06-12)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the ``Isaac-Reorient-KukaAllegro-Camera`` and ``Isaac-Lift-KukaAllegro-Camera`` vision
  environments.

Changed
^^^^^^^

* **Breaking:** Split the KukaAllegro dexsuite camera (vision) configuration out of the state task
  into dedicated ``-Camera`` environments, matching the cartpole layout. The base state tasks
  (``Isaac-Reorient-KukaAllegro``, ``Isaac-Lift-KukaAllegro``) no longer accept the
  ``presets=single_camera`` / ``presets=duo_camera`` selectors; use the new camera tasks instead:

  * ``Isaac-Lift-KukaAllegro`` + ``presets=single_camera`` → ``Isaac-Lift-KukaAllegro-Camera``.
  * ``Isaac-Reorient-KukaAllegro`` + ``presets=single_camera`` → ``Isaac-Reorient-KukaAllegro-Camera``.

  The ``single_camera`` / ``duo_camera`` (and the camera data-type / renderer-backend) selectors now
  live on the ``-Camera`` tasks. The camera configs were moved to a dedicated
  ``dexsuite_kuka_allegro_camera_env_cfg`` module whose env configs inherit from the state base.
* **Breaking:** Renamed the Dexsuite Kuka-Allegro environment IDs to drop the ``Dexsuite`` prefix and
  the ``-v0`` version suffix. Update ``gym.make`` / ``--task`` calls:

  * ``Isaac-Dexsuite-Kuka-Allegro-Reorient-v0`` → ``Isaac-Reorient-KukaAllegro``.
  * ``Isaac-Dexsuite-Kuka-Allegro-Reorient-Play-v0`` → ``Isaac-Reorient-KukaAllegro-Play``.
  * ``Isaac-Dexsuite-Kuka-Allegro-Lift-v0`` → ``Isaac-Lift-KukaAllegro``.
  * ``Isaac-Dexsuite-Kuka-Allegro-Lift-Play-v0`` → ``Isaac-Lift-KukaAllegro-Play``.
* **Breaking:** Dropped the ``-v0`` version suffix from the core locomotion-velocity environment IDs
  (AnymalD, Cassie, Digit, G1, H1, Spot, UnitreeGo2; ``Flat`` and ``Rough``, plus their ``-Play``
  variants). Multi-word robot names also drop the internal ``-`` (``-`` now separates task aspects
  only): ``Isaac-Velocity-Flat-Anymal-D-v0`` → ``Isaac-Velocity-Flat-AnymalD`` and
  ``Isaac-Velocity-Flat-Unitree-Go2-v0`` → ``Isaac-Velocity-Flat-UnitreeGo2``. Update ``gym.make`` /
  ``--task`` calls accordingly. The ``isaaclab_tasks.core.velocity`` Python API
  (:class:`~isaaclab_tasks.core.velocity.velocity_env_cfg.LocomotionVelocityRoughEnvCfg`, the
  shared ``mdp`` module, per-robot configs, and agent configs) is unchanged, so the contributed and
  experimental locomotion tasks that build on it continue to work. (Those tasks keep their ``-v0`` /
  ``-Warp-v0`` suffixes; the robot-name spelling change is covered separately.)
* **Breaking:** Multi-word robot names in Gym environment IDs are now written in CamelCase, since
  ``-`` is reserved for separating task-name aspects (task / object / robot / workflow / variant).
  This applies across the core, contributed, and experimental (Warp) tasks. Update ``gym.make`` /
  ``--task`` calls; the surrounding ID structure and any ``-v0`` / ``-Warp-v0`` suffix are otherwise
  unchanged:

  * ``Anymal-B`` → ``AnymalB``, ``Anymal-C`` → ``AnymalC``, ``Anymal-D`` → ``AnymalD``.
  * ``Unitree-A1`` → ``UnitreeA1``, ``Unitree-Go1`` → ``UnitreeGo1``, ``Unitree-Go2`` → ``UnitreeGo2``.
  * ``Kuka-Allegro`` → ``KukaAllegro``.
  * ``OpenArm-Bi`` → ``OpenArmBi``.

  For example ``Isaac-Velocity-Rough-Anymal-C-v0`` → ``Isaac-Velocity-Rough-AnymalC-v0`` and
  ``Isaac-Reach-OpenArm-Bi-v0`` → ``Isaac-Reach-OpenArmBi-v0``.


6.0.0 (2026-06-11)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a config-time check that raises a clear error when a surface-gripper (suction)
  stacking task is run with the Newton physics backend, which has no surface-gripper
  implementation, instead of failing later during scene creation.
* Added a config-time check that raises a clear error when an Agibot place task is run
  with the Newton physics backend, whose USD parser rejects the robot's reversed
  gripper joints, instead of failing later during scene creation.
* Added a ``preferred_checkpoint`` regex argument to :func:`~isaaclab_tasks.utils.parse_cfg.get_checkpoint_path`
  that is matched before ``checkpoint`` and wins when it matches, otherwise resolution falls back to ``checkpoint``.

Changed
^^^^^^^

* Migrated the Stack-Cube (UR10, Galbot) and Place (Agibot) manipulation tasks to
  Lab 3.0 multi-backend physics by exposing a ``PhysicsCfg`` preset
  (``physics=physx`` / ``physics=newton_mjwarp``) instead of a hard-coded
  :class:`~isaaclab_physx.physics.PhysxCfg`.
* **Breaking:** Consolidated the in-hand reorientation tasks into a single
  :mod:`isaaclab_tasks.core.reorient` package. The former ``isaaclab_tasks.core.allegro_hand``
  (direct) and ``isaaclab_tasks.core.inhand.config.allegro_hand`` (manager-based) tasks moved
  under :mod:`isaaclab_tasks.core.reorient.config.allegro_hand`, and ``isaaclab_tasks.core.shadow_hand``
  moved under :mod:`isaaclab_tasks.core.reorient.config.shadow_hand`. The shared direct base environment
  ``isaaclab_tasks.core.inhand_manipulation.inhand_manipulation_env.InHandManipulationEnv`` was
  renamed to :class:`isaaclab_tasks.core.reorient.reorient_direct_env.ReorientDirectEnv`, and the
  shared manager-based base configuration to
  :class:`isaaclab_tasks.core.reorient.reorient_manager_env_cfg.ReorientObjectEnvCfg`. Update imports
  such as ``from isaaclab_tasks.core.shadow_hand.shadow_hand_env_cfg import ShadowHandRobotCfg`` to
  ``from isaaclab_tasks.core.reorient.config.shadow_hand.shadow_hand_env_cfg import ShadowHandRobotCfg``.
* **Breaking:** Within :mod:`isaaclab_tasks.core.reorient.config.allegro_hand`, the workflow-specific
  config modules carry a ``_direct_`` / ``_manager_`` infix
  (:mod:`~isaaclab_tasks.core.reorient.config.allegro_hand.allegro_hand_direct_env_cfg` and
  :mod:`~isaaclab_tasks.core.reorient.config.allegro_hand.allegro_hand_manager_env_cfg`), and the colliding
  ``rl_games`` / ``skrl`` agent configs were renamed accordingly (e.g. ``rl_games_ppo_cfg.yaml`` →
  ``rl_games_direct_ppo_cfg.yaml`` / ``rl_games_manager_ppo_cfg.yaml``). The direct and
  manager-based ``rsl_rl`` runner configs (``AllegroHandPPORunnerCfg`` and ``AllegroCubePPORunnerCfg``)
  now live together in ``reorient.config.allegro_hand.agents.rsl_rl_ppo_cfg``.
* **Breaking:** Renamed the camera-based shadow hand task from ``Vision`` to ``Camera``. The env
  modules ``shadow_hand_vision_env`` / ``shadow_hand_vision_env_cfg`` became
  :mod:`~isaaclab_tasks.core.reorient.config.shadow_hand.shadow_hand_camera_env` /
  :mod:`~isaaclab_tasks.core.reorient.config.shadow_hand.shadow_hand_camera_env_cfg`, and the
  ``ShadowHandVision*`` classes (env, env cfg, runner cfg) became ``ShadowHandCamera*``.
* Promoted the task-local ``reset_joints_within_limits_range`` event term to the core
  :class:`~isaaclab.envs.mdp.events.reset_joints_within_limits_range`; it is still accessible via
  ``isaaclab_tasks.core.reorient.mdp`` through the core re-export.
* **Breaking:** Moved the multi-agent Shadow Hand Over task to the top-level
  :mod:`isaaclab_tasks.core.handover` package and renamed ``ShadowHandOverEnv`` /
  ``ShadowHandOverEnvCfg`` to :class:`~isaaclab_tasks.core.handover.handover_env.HandoverEnv` /
  :class:`~isaaclab_tasks.core.handover.handover_env_cfg.HandoverEnvCfg`.
* **Breaking:** Renamed the Gym environment IDs: dropped the ``-v0`` version suffix, renamed
  ``Repose-Cube`` to ``Reorient-Cube`` and the camera variants from ``Vision`` to ``Camera``. The
  manager-based workflow carries no workflow suffix while the direct workflow keeps ``-Direct``.
  Update ``gym.make`` / ``--task`` calls:

  * ``Isaac-Repose-Cube-Allegro-v0`` → ``Isaac-Reorient-Cube-Allegro``.
  * ``Isaac-Repose-Cube-Allegro-Play-v0`` → ``Isaac-Reorient-Cube-Allegro-Play``.
  * ``Isaac-Repose-Cube-Allegro-Direct-v0`` → ``Isaac-Reorient-Cube-Allegro-Direct``.
  * ``Isaac-Repose-Cube-Shadow-Direct-v0`` → ``Isaac-Reorient-Cube-Shadow-Direct``.
  * ``Isaac-Repose-Cube-Shadow-OpenAI-FF-Direct-v0`` → ``Isaac-Reorient-Cube-Shadow-OpenAI-FF-Direct``.
  * ``Isaac-Repose-Cube-Shadow-OpenAI-LSTM-Direct-v0`` → ``Isaac-Reorient-Cube-Shadow-OpenAI-LSTM-Direct``.
  * ``Isaac-Repose-Cube-Shadow-Vision-Direct-v0`` → ``Isaac-Reorient-Cube-Shadow-Camera-Direct``.
  * ``Isaac-Repose-Cube-Shadow-Vision-Direct-Play-v0`` → ``Isaac-Reorient-Cube-Shadow-Camera-Direct-Play``.
  * ``Isaac-Repose-Cube-Shadow-Vision-Benchmark-Direct-v0`` → ``Isaac-Reorient-Cube-Shadow-Camera-Benchmark-Direct``.
  * ``Isaac-Shadow-Hand-Over-Direct-v0`` → ``Isaac-Shadow-Handover-Direct``.
* **Breaking:** Consolidated the Franka cabinet (open-drawer) tasks into the single
  :mod:`isaaclab_tasks.core.cabinet` package. The former ``isaaclab_tasks.core.franka_cabinet``
  direct task moved in: the env ``FrankaCabinetEnv`` became the robot-agnostic
  :class:`~isaaclab_tasks.core.cabinet.cabinet_direct_env.CabinetDirectEnv` (at the package root,
  alongside the manager-based :class:`~isaaclab_tasks.core.cabinet.cabinet_env_cfg.CabinetEnvCfg`).
  Its config ``FrankaCabinetEnvCfg`` (a ``DirectRLEnvCfg``) was split into a robot-agnostic base
  :class:`~isaaclab_tasks.core.cabinet.cabinet_direct_env_cfg.CabinetDirectEnvCfg` (at the package
  root, with the robot left unset) and the Franka subclass
  :class:`~isaaclab_tasks.core.cabinet.config.franka.cabinet_direct_env_cfg.FrankaCabinetDirectEnvCfg`
  (which supplies the arm). The split also avoids clashing with the manager-based
  ``FrankaCabinetEnvCfg`` in :mod:`~isaaclab_tasks.core.cabinet.config.franka.joint_pos_env_cfg`.
* **Breaking:** Renamed the Gym environment IDs: dropped the ``-v0`` version suffix and unified the
  direct task under the manager's ``Open-Drawer-Franka`` name with a ``-Direct`` suffix. Update
  ``gym.make`` / ``--task`` calls:

  * ``Isaac-Open-Drawer-Franka-v0`` → ``Isaac-Open-Drawer-Franka``.
  * ``Isaac-Open-Drawer-Franka-Play-v0`` → ``Isaac-Open-Drawer-Franka-Play``.
  * ``Isaac-Franka-Cabinet-Direct-v0`` → ``Isaac-Open-Drawer-Franka-Direct``.
* **Breaking:** Merged the direct and manager agent configs into
  ``isaaclab_tasks.core.cabinet.config.franka.agents``. The colliding ``rl_games`` / ``skrl`` configs
  carry a ``_direct_`` / ``_manager_`` infix (e.g. ``rl_games_manager_ppo_cfg.yaml`` /
  ``rl_games_direct_ppo_cfg.yaml``), and the ``rsl_rl`` runner configs ``CabinetPPORunnerCfg``
  (manager) and ``FrankaCabinetPPORunnerCfg`` (direct) now live together in
  ``cabinet.config.franka.agents.rsl_rl_ppo_cfg``.
* **Breaking:** Renamed the cart double pendulum task to ``pendulum``. The package moved from
  ``isaaclab_tasks.core.cart_double_pendulum`` to :mod:`isaaclab_tasks.core.pendulum`, the env
  ``CartDoublePendulumEnv`` / ``CartDoublePendulumEnvCfg`` became
  :class:`~isaaclab_tasks.core.pendulum.pendulum_env.PendulumEnv` /
  :class:`~isaaclab_tasks.core.pendulum.pendulum_env_cfg.PendulumEnvCfg`, and the Gym environment ID
  ``Isaac-Cart-Double-Pendulum-Direct`` became ``Isaac-Pendulum-Direct``. The
  ``CART_DOUBLE_PENDULUM_CFG`` robot asset in :mod:`isaaclab_assets` is unchanged.
* Removed the per-environment ``try/except ImportError`` guards around the
  ``isaacteleop`` / ``isaaclab_teleop`` imports in the Galbot, Franka, GR1T2
  nut-pour, and GR1T2 exhaust-pipe task configs. The imports are now
  unconditional, matching the other teleop task configs, now that
  :class:`~isaaclab_teleop.IsaacTeleopCfg` no longer requires the optional
  ``isaacteleop`` package at import time. No migration is needed:
  ``isaaclab_teleop`` ships with Isaac Lab and teleoperation behavior is
  unchanged.

Fixed
^^^^^

* Fixed the Galbot cube-stack tasks (``Isaac-Stack-Cube-Galbot-Left-Arm-Gripper-RmpFlow-v0``
  and ``Isaac-Stack-Cube-Galbot-Right-Arm-Suction-RmpFlow-v0``) failing to parse with
  ``No module named 'isaacteleop'`` when the optional ``isaacteleop`` dependency is not
  installed (e.g. on DGX Spark). The ``isaaclab_teleop`` import and XR pipeline setup are
  now guarded behind an availability check, matching the Franka stack configs, so
  keyboard/spacemouse teleoperation works without ``isaacteleop``.
* Removed an unused ``joint_positions`` parameter from the cabinet direct environment's reward
  computation.
* Fixed ``rl_games`` and ``sb3`` play failing to load a checkpoint on short runs where the preferred
  best/final checkpoint has not been written yet. They now prefer the best (``rl_games``) or final
  (``sb3``) checkpoint and fall back to the latest available checkpoint when it is missing. Numbered
  checkpoint filenames are now sorted naturally so epoch 10 is selected after epoch 9.


5.0.1 (2026-06-10)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed ``rendering_test_utils`` to use a shared :func:`_make_sensor_data_type_params` helper
  for building the physics backend, renderer, and camera sensor data type test matrix, making it
  easier to extend with additional data types.

Fixed
^^^^^

* Fixed native keyboard, gamepad, and SpaceMouse teleoperation for the Franka reach tasks. These
  devices emit a 6D SE(3) delta command, which only matches the relative-IK action space, so they
  are now configured on ``Isaac-Reach-Franka-IK-Rel-v0`` instead of the shared ``ReachEnvCfg`` base.
  Previously the absolute-IK variant (``Isaac-Reach-Franka-IK-Abs-v0``, 7D pose action) and the
  joint-position variant inherited these devices and raised an invalid action shape error when
  teleoperated.
* Fixed the tiled camera visualizer tutorial to use the current launcher imports
  and select task-appropriate camera sources for Kit and Newton visualizers.


5.0.0 (2026-06-09)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Consolidated the rigid and soft Franka lifting tasks into a single
  :mod:`isaaclab_tasks.core.lift` package. The former ``isaaclab_tasks.core.lift_franka_soft``
  package moved under :mod:`isaaclab_tasks.core.lift.config.franka_soft`, alongside the existing
  rigid ``franka`` config, to keep the rigid and soft variants separated. Update imports such as
  ``from isaaclab_tasks.core.lift_franka_soft.franka_soft_env_cfg import FrankaSoftEnvCfg`` to
  ``from isaaclab_tasks.core.lift.config.franka_soft.franka_soft_env_cfg import FrankaSoftEnvCfg``.
  The deformable MDP terms were merged into the shared :mod:`isaaclab_tasks.core.lift.mdp` package
  (rather than a separate per-variant ``mdp``); import them from there, e.g.
  ``from isaaclab_tasks.core.lift.mdp import deformable_lifted``.
* **Breaking:** Renamed the lift Gym environment IDs to drop the ``-v0`` version suffix. Update
  ``gym.make`` / ``--task`` calls:

  * ``Isaac-Lift-Cube-Franka-v0`` → ``Isaac-Lift-Cube-Franka``.
  * ``Isaac-Lift-Cube-Franka-Play-v0`` → ``Isaac-Lift-Cube-Franka-Play``.
  * ``Isaac-Lift-Soft-Franka-v0`` → ``Isaac-Lift-Soft-Franka``.
  * ``Isaac-Lift-Cloth-Franka-v0`` → ``Isaac-Lift-Cloth-Franka``.

Fixed
^^^^^

* Increased the AutoMate assembly and disassembly PhysX GPU collision stack to avoid dropped contacts at the default 128 environments.
* Updated AutoMate run helpers and docs to reject placeholder assembly IDs before launching simulation.
* Renamed the ``Isaac-Lift-Cloth-Franka`` physics preset from the misspelled ``newton_mjwarp_vdb``
  to ``newton_mjwarp_vbd``, matching the soft-body task and the underlying VBD solver. The cloth
  ``RewardsCfg``, which duplicated the soft task's rewards verbatim, is now inherited instead of
  redefined.
* Removed AutoMate's Numba dependency by replacing the SoftDTW helper with a
  Torch implementation.


4.0.0 (2026-06-07)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Renamed the reach Gym environment IDs to drop the ``-v0`` version suffix. The
  robot name is kept in the ID and the manager-based workflow carries no workflow suffix. Update
  ``gym.make`` / ``--task`` calls:

  * ``Isaac-Reach-Franka-v0`` → ``Isaac-Reach-Franka``.
  * ``Isaac-Reach-Franka-Play-v0`` → ``Isaac-Reach-Franka-Play``.
  * ``Isaac-Reach-Franka-OSC-v0`` → ``Isaac-Reach-Franka-OSC``.
  * ``Isaac-Reach-Franka-OSC-Play-v0`` → ``Isaac-Reach-Franka-OSC-Play``.
  * ``Isaac-Reach-UR10-v0`` → ``Isaac-Reach-UR10``.
  * ``Isaac-Reach-UR10-Play-v0`` → ``Isaac-Reach-UR10-Play``.
* Renamed the RSL-RL experiment name for the Franka reach task from ``franka_reach`` to
  ``reach_franka`` so it matches the other Franka reach agent configs and the UR10 reach task.
* **Breaking:** Moved the reach pose-tracking reward terms ``position_command_error``,
  ``position_command_error_tanh`` and ``orientation_command_error`` to the shared
  :mod:`isaaclab.envs.mdp` terms and removed the ``isaaclab_tasks.core.reach.mdp`` package. Import
  these terms from :mod:`isaaclab.envs.mdp` instead, e.g. replace
  ``import isaaclab_tasks.core.reach.mdp as mdp`` with ``import isaaclab.envs.mdp as mdp``.


3.0.0 (2026-06-06)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added validation for the typed preset selectors ``physics=NAME`` and
  ``renderer=NAME`` during Hydra resolution. A typed selector is now enforced
  to resolve against a config of that type (a
  :class:`~isaaclab.physics.PhysicsCfg` / renderer config) at least once;
  selecting one on a task that only exposes the name as an unrelated preset
  (e.g. a scalar or sensor variant) raises a descriptive :class:`ValueError`
  instead of silently leaving the backend unchanged. The free-form
  ``presets=NAME`` broadcast is trusted and not enforced.

Changed
^^^^^^^

* **Breaking:** Grouped the ant and humanoid locomotion tasks under a new
  :mod:`isaaclab_tasks.core.locomotion` package, each as a subpackage
  (:mod:`isaaclab_tasks.core.locomotion.ant` and :mod:`isaaclab_tasks.core.locomotion.humanoid`).
  The two subpackages share the direct-workflow base environment
  (:mod:`isaaclab_tasks.core.locomotion.locomotion_direct_env`, previously
  ``isaaclab_tasks.core.direct_locomotion.locomotion_env``) and the manager-workflow MDP terms
  (:mod:`isaaclab_tasks.core.locomotion.mdp`, previously
  ``isaaclab_tasks.core.manager_humanoid.mdp``).
* **Breaking:** Merged the direct-workflow and manager-based-workflow ant and humanoid task
  packages into the per-task subpackages above; the former ``isaaclab_tasks.core.direct_ant``,
  ``isaaclab_tasks.core.manager_ant``, ``isaaclab_tasks.core.direct_humanoid`` and
  ``isaaclab_tasks.core.manager_humanoid`` packages were removed. Module files now carry a
  ``_direct_`` or ``_manager_`` infix to disambiguate the two workflows. Update imports, e.g.:

  * ``from isaaclab_tasks.core.direct_ant.ant_env import AntEnv`` →
    ``from isaaclab_tasks.core.locomotion.ant.ant_direct_env import AntEnv``.
  * ``from isaaclab_tasks.core.manager_humanoid.humanoid_env_cfg import HumanoidEnvCfg`` →
    ``from isaaclab_tasks.core.locomotion.humanoid.humanoid_manager_env_cfg import HumanoidEnvCfg``.

  The near-identical per-workflow ``rsl_rl_ppo_cfg`` modules were consolidated; each subpackage's
  ``agents.rsl_rl_ppo_cfg`` now exposes a manager-based runner cfg (:class:`AntPPORunnerCfg` /
  :class:`HumanoidPPORunnerCfg`) and a direct-workflow subclass (:class:`AntDirectPPORunnerCfg` /
  :class:`HumanoidDirectPPORunnerCfg`).
* **Breaking:** Renamed the ant and humanoid Gym environment IDs to drop the ``-v0`` version suffix
  and mark the direct-workflow tasks with an explicit ``-Direct`` suffix. The manager-based workflow
  is the default and carries no workflow suffix. Update ``gym.make`` / ``--task`` calls:

  * ``Isaac-Ant-Direct-v0`` → ``Isaac-Ant-Direct``.
  * ``Isaac-Ant-v0`` → ``Isaac-Ant``.
  * ``Isaac-Humanoid-Direct-v0`` → ``Isaac-Humanoid-Direct``.
  * ``Isaac-Humanoid-v0`` → ``Isaac-Humanoid``.
* **Breaking:** Renamed the cart double pendulum Gym environment ID to drop the ``-v0`` version
  suffix. Update ``gym.make`` / ``--task`` calls:

  * ``Isaac-Cart-Double-Pendulum-Direct-v0`` → ``Isaac-Cart-Double-Pendulum-Direct``.
* Changed :class:`~isaaclab_tasks.core.cartpole.cartpole_direct_camera_env.CartpoleCameraEnv`
  to route image normalization through
  :func:`isaaclab.utils.images.normalize_camera_image` and defer the normalize past the
  frame-stack buffer for RGB-like data types, improving cartpole-camera frame-stacking
  throughput.
* **Breaking:** Removed ``isaaclab_tasks.utils.fold_preset_tokens``.
  :func:`~isaaclab_tasks.utils.preset_cli.setup_preset_cli` now returns the
  ``physics=`` / ``renderer=`` / ``presets=`` tokens verbatim, and
  :func:`~isaaclab_tasks.utils.hydra.register_task` parses them directly.
  Scripts assign the remainder to ``sys.argv`` unchanged (drop the
  ``fold_preset_tokens(...)`` wrapper).

Removed
^^^^^^^

* Removed the unused ``rew_scale_cart_pos`` field from
  :class:`~isaaclab_tasks.core.cart_double_pendulum.cart_double_pendulum_env_cfg.CartDoublePendulumEnvCfg`.
  It defaulted to ``0`` and was never applied to any reward term, so removing it does not change
  training behavior.


2.0.3 (2026-06-05)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed Newton task presets to rely on iterative MuJoCo Warp line search.


2.0.2 (2026-06-04)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added rsl_rl vision training configs for the cartpole camera tasks. The
  :obj:`Isaac-Cartpole-Camera-Direct` and :obj:`Isaac-Cartpole-Camera` tasks
  now expose an ``rsl_rl_cfg_entry_point`` using a CNN policy for the raw
  RGB/depth pipelines, and :obj:`Isaac-Cartpole-Camera` additionally exposes an
  ``rsl_rl_feature_cfg_entry_point`` with an MLP policy for the pretrained
  ResNet18 and Theia-Tiny feature pipelines.

Changed
^^^^^^^

* Consolidated the direct cartpole camera env and config into a single
  ``CartpoleCameraEnv`` / ``CartpoleCameraEnvCfg`` pair (in
  ``cartpole_direct_camera_env`` / ``cartpole_direct_camera_env_cfg``). The
  separate ``CartpoleCameraPresetsEnv`` env class and
  ``cartpole_direct_camera_presets_env`` /
  ``cartpole_direct_camera_presets_env_cfg`` modules were removed; frame
  stacking is now built into ``CartpoleCameraEnv`` and stays gated on the
  Newton + Warp backend combo. ``CartpoleCameraEnv`` now subclasses
  :class:`~isaaclab_tasks.core.cartpole.cartpole_direct_env.CartpoleEnv` and
  ``CartpoleCameraEnvCfg`` subclasses
  :class:`~isaaclab_tasks.core.cartpole.cartpole_direct_env_cfg.CartpoleEnvCfg`,
  overriding only the camera-specific fields to remove duplication.
* Reworked the manager-based cartpole camera env into a preset-driven
  :class:`~isaaclab_tasks.core.cartpole.cartpole_manager_camera_env_cfg.CartpoleCameraEnvCfg`,
  mirroring the direct env. The camera data type and rendering backend (RTX,
  OmniverseRTX, Newton + Warp) are now selectable through the ``presets=``
  selector, e.g. ``presets=depth`` or ``presets=newton_renderer``.
* Consolidated the cartpole physics-backend presets into a single shared
  ``CartpolePhysicsCfg``. The direct camera task (:obj:`Isaac-Cartpole-Camera-Direct`)
  now uses the same tuned Newton solver settings as the other cartpole tasks
  instead of the solver defaults.
* **Breaking:** The cartpole camera tasks (:obj:`Isaac-Cartpole-Camera-Direct`
  and :obj:`Isaac-Cartpole-Camera`) now emit channel-first ``[C, H, W]`` image
  observations instead of channel-last ``[H, W, C]``, matching the layout
  expected by the rsl_rl CNN policy. The bundled rl_games and skrl configs were
  updated accordingly (``permute_input: False`` / no input permute); custom
  agent configs that assumed channel-last observations must drop their
  NHWC-to-NCHW permute.

Removed
^^^^^^^

* Removed the orphaned per-datatype direct cartpole camera cfg subclasses
  ``CartpoleDepthCameraEnvCfg``, ``CartpoleAlbedoCameraEnvCfg``,
  ``CartpoleSimpleShadingConstantCameraEnvCfg``,
  ``CartpoleSimpleShadingDiffuseCameraEnvCfg`` and
  ``CartpoleSimpleShadingFullCameraEnvCfg``. These were left over from the
  pre-preset design and no longer back any task. Select the datatype through
  the preset-based :obj:`Isaac-Cartpole-Camera-Direct` task instead, e.g.
  ``presets=depth`` or ``presets=albedo``.
* Removed ``CartpoleRGBCameraEnvCfg`` from
  ``isaaclab_tasks.core.cartpole.cartpole_direct_camera_env_cfg``. The cartpole
  camera showcase now defines its own equivalent base cfg.
* Removed the per-pipeline manager cartpole camera cfg subclasses
  ``CartpoleRGBCameraEnvCfg``, ``CartpoleDepthCameraEnvCfg``,
  ``CartpoleResNet18CameraEnvCfg`` and ``CartpoleTheiaTinyCameraEnvCfg`` along
  with their dedicated scene cfgs. Select the pipeline through the preset-based
  :obj:`Isaac-Cartpole-Camera` task instead, e.g. ``presets=rgb``,
  ``presets=depth``, ``presets=resnet18`` or ``presets=theia_tiny``.


2.0.1 (2026-06-03)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* **Breaking:** Removed the ``isaaclab_tasks.utils.sim_launcher`` module alias and the
  ``add_launcher_args``, ``launch_simulation``, and ``make_physics_cfg`` re-exports from
  ``isaaclab_tasks.utils``. Import them from :mod:`isaaclab.app` instead, e.g.
  ``from isaaclab.app import launch_simulation``.


2.0.0 (2026-06-02)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added validation in :mod:`isaaclab_tasks.utils.sim_launcher` that raises a descriptive
  error when an unsupported physics/renderer/visualizer combination is requested
  (e.g. the kitless OVRTX renderer paired with Isaac Sim PhysX or the Kit visualizer),
  pointing users at the correct preset instead of failing later with an opaque runtime error.
*  Updates shadow hand newton scene to use MJCF version of the hand
* Added four consolidated Cartpole perception tasks that subsume 35
  per-variant task IDs via the typed preset CLI (#5587):
  ``Isaac-Cartpole-Camera-Direct-v0``, ``Isaac-Cartpole-Camera-v0``,
  ``Isaac-Cartpole-Showcase-Direct-v0``, and
  ``Isaac-Cartpole-Camera-Showcase-Direct-v0``. Variant (data type,
  observation pipeline, gym-space shape) selected at runtime via
  ``presets=<name>``; agent yaml selected via
  ``--agent=<entry_point_name>`` for the manager perception feature
  policies and all non-default showcase shapes.
* Added a ``deprecated`` convention for retired gym task registrations:
  a ``gym.register`` kwarg with shape
  ``{"alias": "--task=NEW [--agent=NAME] presets=NAME"}`` holding the
  equivalent migration command. The dict shape is open for future
  fields (``reason``, ``removed_in``, ...). :func:`isaaclab_tasks.utils.parse_cfg.load_cfg_from_registry`
  reads ``kwargs["deprecated"]["alias"]`` when loading an
  ``env_cfg_entry_point`` and emits a :class:`FutureWarning`
  naming the new command.

Changed
^^^^^^^

* Changed the default number of environments for
  ``Isaac-Navigation-3DObstacles-ARL-Robot-1-v0`` to ``1024``. Set
  ``--num_envs`` or ``env.scene.num_envs`` to use a different value.
* **Breaking:** Restructured :mod:`isaaclab_tasks` into a flat ``core`` / ``contrib`` layout.
  Task families now live directly under :mod:`isaaclab_tasks.core` (maintained tasks) or
  :mod:`isaaclab_tasks.contrib` (contributed tasks), replacing the previous
  ``direct`` / ``manager_based`` workflow grouping and the ``classic`` / ``manipulation`` /
  ``locomotion`` domain sub-packages. Registered Gym environment IDs are unchanged, so
  ``gym.make("Isaac-...")`` calls continue to work; only Python import paths changed.
  Update imports such as
  ``from isaaclab_tasks.manager_based.manipulation.lift.lift_env_cfg import LiftEnvCfg`` to
  ``from isaaclab_tasks.core.lift.lift_env_cfg import LiftEnvCfg``, and
  ``from isaaclab_tasks.manager_based.manipulation.stack...`` to
  ``from isaaclab_tasks.contrib.stack...``. Tasks that exist in both workflows are now
  disambiguated by a workflow prefix (e.g. :mod:`isaaclab_tasks.core.manager_cartpole` and
  :mod:`isaaclab_tasks.core.direct_cartpole`).
* **Breaking:** Removed 35 per-variant Cartpole task IDs (7 Direct camera,
  4 manager-based camera, 15 proprioceptive showcase, 9 camera-based
  showcase) and the ``deprecated`` ``gym.register`` kwarg that flagged
  them as aliases. Use the consolidated tasks
  (``Isaac-Cartpole-Camera-Direct``, ``Isaac-Cartpole-Camera``,
  ``Isaac-Cartpole-Showcase-Direct``,
  ``Isaac-Cartpole-Camera-Showcase-Direct``) with ``presets=<name>``
  to select the variant:

  * ``Isaac-Cartpole-{RGB,Depth,Albedo,SimpleShading-*}-Camera-Direct-v0``
    and ``Isaac-Cartpole-Camera-Presets-Direct-v0`` →
    ``--task=Isaac-Cartpole-Camera-Direct [presets=<rgb|depth|albedo|simple_shading_*>]``.
  * ``Isaac-Cartpole-{RGB,Depth}-v0`` →
    ``--task=Isaac-Cartpole-Camera [presets=<rgb|depth>]``.
  * ``Isaac-Cartpole-RGB-{ResNet18,TheiaTiny}-v0`` →
    ``--task=Isaac-Cartpole-Camera --agent=rl_games_feature_cfg_entry_point presets=<resnet18|theia_tiny>``.
  * ``Isaac-Cartpole-Showcase-<Obs>-<Action>-Direct-v0`` →
    ``--task=Isaac-Cartpole-Showcase-Direct [--agent=skrl_<obs>_<action>_cfg_entry_point] presets=<obs>_<action>``.
  * ``Isaac-Cartpole-Camera-Showcase-<Obs>-<Action>-Direct-v0`` →
    ``--task=Isaac-Cartpole-Camera-Showcase-Direct [--agent=skrl_<obs>_<action>_cfg_entry_point] presets=<obs>_<action>``.
* **Breaking:** Dropped the ``-Manager`` suffix from the manager-based cartpole task IDs so the
  default (manager-based) workflow carries no workflow suffix; the direct-workflow tasks keep
  their explicit ``-Direct`` suffix. Update ``gym.make`` / ``--task`` calls:

  * ``Isaac-Cartpole-Manager`` → ``Isaac-Cartpole``.
  * ``Isaac-Cartpole-Camera-Manager`` → ``Isaac-Cartpole-Camera``.
* **Breaking:** Merged the direct-workflow and manager-based-workflow cartpole task packages
  (``isaaclab_tasks.core.direct_cartpole`` and ``isaaclab_tasks.core.manager_cartpole``) into a
  single flat :mod:`isaaclab_tasks.core.cartpole` package. Module files now carry a ``_direct_``
  or ``_manager_`` infix to disambiguate the two workflows. Update imports such as
  ``from isaaclab_tasks.core.direct_cartpole.cartpole_env import CartpoleEnv`` to
  ``from isaaclab_tasks.core.cartpole.cartpole_direct_env import CartpoleEnv``, and
  ``from isaaclab_tasks.core.manager_cartpole.cartpole_env_cfg import CartpoleEnvCfg`` to
  ``from isaaclab_tasks.core.cartpole.cartpole_manager_env_cfg import CartpoleEnvCfg``.
* **Breaking:** Renamed the cartpole Gym environment IDs to drop the ``-v0`` version suffix
  and mark the direct-workflow tasks with an explicit ``-Direct`` suffix. The manager-based
  workflow is the default and carries no workflow suffix. Update ``gym.make`` / ``--task`` calls:

  * ``Isaac-Cartpole-Direct-v0`` → ``Isaac-Cartpole-Direct``.
  * ``Isaac-Cartpole-Camera-Direct-v0`` → ``Isaac-Cartpole-Camera-Direct``.
  * ``Isaac-Cartpole-v0`` → ``Isaac-Cartpole``.
  * ``Isaac-Cartpole-Camera-v0`` → ``Isaac-Cartpole-Camera``.
  * ``Isaac-Cartpole-Showcase-Direct-v0`` → ``Isaac-Cartpole-Showcase-Direct``.
  * ``Isaac-Cartpole-Camera-Showcase-Direct-v0`` → ``Isaac-Cartpole-Camera-Showcase-Direct``.

Deprecated
^^^^^^^^^^

* Deprecated 35 per-variant Cartpole task IDs (7 Direct-backend camera,
  4 manager-based camera, 15 proprioceptive showcase, 9 camera-based
  showcase) in favor of the four consolidated tasks above. Each retired
  ID still loads and emits a :class:`FutureWarning` naming the
  consolidated task and the equivalent ``presets=<name>`` (plus
  ``--agent=<entry_point_name>`` where required) invocation. The
  ``env_cfg_entry_point`` of each retired ID keeps pointing at the
  historical per-variant cfg subclass so retired IDs stay bit-for-bit
  identical to their pre-deprecation behavior; only the deprecation
  warning is layered on top via the new ``deprecated`` kwarg. The historical subclasses (e.g. ``CartpoleRGBCameraEnvCfg``,
  ``CartpoleAlbedoCameraEnvCfg``, ``BoxBoxEnvCfg``, ...) are kept for
  one release alongside the consolidated cfgs and will be removed
  together with the retired task IDs. Full migration table is in the
  PR description.

Removed
^^^^^^^

* Removed the ``Isaac-Quadcopter-Direct-v0``, ``Isaac-Lift-Teddy-Bear-Franka-IK-Abs-v0``,
  ``Isaac-Repose-Cube-Allegro-NoVelObs-v0`` and ``Isaac-Repose-Cube-Allegro-NoVelObs-Play-v0``
  environments.

Fixed
^^^^^

* Fixed kitless launch handling for explicit ``--viz none`` requests.
* Fixed benchmark and environment scripts (``scripts/benchmarks/benchmark_{rsl_rl,rlgames,non_rl}.py``,
  ``scripts/environments/{list_envs,random_agent,zero_agent,export_IODescriptors}.py``) failing with
  ``gymnasium.error.NameNotFound`` for ``-Warp-v0`` task variants. Added the conditional
  ``isaaclab_tasks_experimental`` import that the RL training scripts already use.
* Fixed the default number of environments for the UR10e Deploy GearAssembly
  tasks so their training configs use less GPU memory.
* Reported a clear error when ``--visualizer kit`` is used with the
  ``ovphysx`` preset, since OvPhysX cannot run alongside the Kit visualizer
  in the same process.
* Fixed DexSuite point-cloud sampling in Newton replicated scenes to read
  object geometry from clone-plan source prims.
* Fixed config loading for Franka relative IK stack environments importing
  forbidden backend modules by replacing legacy OpenXR ``teleop_devices`` with
  keyboard and spacemouse entries.


1.10.1 (2026-05-21)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Removed the stale file-level ``@pytest.mark.xfail`` decorator on
  ``test_environments_newton`` (the cited Hydra deep-nesting issue was already
  resolved by PR #5029 and follow-ups #5130 / #5177).


1.10.0 (2026-05-20)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab_tasks.utils.preset_cli.enumerate_task_presets` public helper that
  returns the available preset names for a registered task, bucketed by selector type
  (``physics=``, ``renderer=``, ``presets=``). Used by tooling such as ``list_envs.py``.
* Added ``--show_presets`` flag to ``scripts/environments/list_envs.py``. When set, a
  **Presets** column is added to the environment table showing physics, renderer, and domain
  preset names available for each environment.
* Added ``Isaac-Assemble-Trocar-G129-Dex3-v0`` and ``Isaac-Assemble-Trocar-G129-Dex3-Eval-v0``
  environments for RL fine-tuning of VLA models with RLinf.
* Added ``ovphysx`` preset to ``isaaclab_tasks.manager_based.locomotion.velocity``
  for use under the OVPhysX backend. ``AnymalDFlatPhysicsCfg`` now exposes
  an ``ovphysx`` member, and the shared ``LocomotionVelocityRoughEnvCfg``
  injects the OVPhysX :class:`~isaaclab_ovphysx.sensors.ContactSensorCfg`
  alongside the existing PhysX and Newton entries so the velocity task
  selects the right contact sensor backend when run with
  ``presets=ovphysx``.
* Added manager-based Franka soft-body lifting environment
  ``Isaac-Lift-Soft-Franka-v0`` as the documented rigid-deformable coupling
  task.

Changed
^^^^^^^

* **Breaking:** Removed the lazy legacy ``teleop_devices`` (``handtracking`` / ``manusvive``)
  accessor on
  :class:`~isaaclab_tasks.manager_based.manipulation.pick_place.pickplace_gr1t2_env_cfg.PickPlaceGR1T2EnvCfg`.
  The env still exposes ``isaac_teleop`` (an :class:`~isaaclab_teleop.IsaacTeleopCfg`), which is
  what the in-tree teleoperation, recording, and replay scripts use by default. Consumers that
  read ``env_cfg.teleop_devices`` directly to build a legacy
  :class:`~isaaclab.devices.openxr.OpenXRDevice` should construct it themselves or migrate to
  :class:`~isaaclab_teleop.IsaacTeleopDevice` (see ``scripts/environments/teleoperation/teleop_se3_agent.py``
  for the migrated pattern).
* Changed Franka soft-object task configs to use backend-specific deformable cfgs.
  Use Newton deformable cfgs from :mod:`isaaclab_newton.sim` or PhysX deformable
  cfgs from :mod:`isaaclab_physx.sim` when customizing these tasks.

Fixed
^^^^^

* Fixed nested :class:`~isaaclab_tasks.utils.hydra.PresetCfg` resolution so
  child preset choices are scoped to the selected parent branch.
* Improved task config resolution time by bypassing Hydra composition when only
  preset selections or plain scalar overrides are used.
* Removed the stale file-level ``@pytest.mark.xfail`` decorator on
  ``test_environments_newton`` (the cited Hydra deep-nesting issue was already
  resolved by PR #5029 and follow-ups #5130 / #5177).


1.9.0 (2026-05-19)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed DexSuite Kuka-Allegro camera RSL-RL PPO examples to use 8 mini-batches per update.
* Changed the robot setup and mount configuration for the Flexiv reach policy
  training environment with ROS inference.


1.8.0 (2026-05-17)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the ``ovphysx`` preset to ``Isaac-Repose-Cube-Allegro-Direct-v0``
  (``ObjectCfg`` and ``PhysicsCfg`` in
  :mod:`isaaclab_tasks.direct.allegro_hand.allegro_hand_env_cfg`), so the
  task can be selected with ``presets=ovphysx`` against the OVPhysX
  backend.  Exercises the OVPhysX :class:`~isaaclab_ovphysx.assets.Articulation`
  (Allegro hand) and :class:`~isaaclab_ovphysx.assets.RigidObject` (cube)
  in the same scene.
* Added raycaster-camera depth presets (``raycaster_depth64``, ``raycaster_depth128``,
  ``raycaster_depth256``) for both base and wrist views in the Dexsuite Kuka-Allegro
  manipulation task, backed by
  :class:`~isaaclab.sensors.ray_caster.MultiMeshRayCasterCamera`. Targets the table,
  ground plane, manipulated object, and robot visuals.


1.7.0 (2026-05-16)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`isaaclab_tasks.utils.preset_target.PresetTarget` -- closed enum
  of typed preset categories (``PHYSICS``, ``RENDERER``, ``DOMAIN``).
* Added :func:`isaaclab_tasks.utils.preset_cli.setup_preset_cli` -- a typed
  selection layer over the ``presets=<csv>`` Hydra-decorator preset flow.
  Recognizes three Hydra-style tokens (``physics=NAME``, ``renderer=NAME``,
  ``presets=NAME[,...]``) and folds them into the existing token. When
  ``--task=X`` is given alongside ``--help``, lists the
  :class:`~isaaclab_tasks.utils.hydra.PresetCfg` variants present in the
  task's env_cfg, bucketed by typed target.
* Added :class:`~isaaclab_tasks.direct.cartpole.cartpole_camera_presets_env.CartpoleCameraPresetsEnv`,
  a subclass of :class:`~isaaclab_tasks.direct.cartpole.cartpole_camera_env.CartpoleCameraEnv` that
  wires :class:`~isaaclab.utils.buffers.CircularBuffer` into the ``Isaac-Cartpole-Camera-Presets-Direct-v0``
  task. ``frame_stack`` defaults to ``2`` for the Newton + Warp combo and ``1`` otherwise;
  CLI overrides via ``env.frame_stack=N`` are respected.

Changed
^^^^^^^

* Changed :mod:`isaaclab_tasks.utils.hydra` to source legacy preset aliases
  from :meth:`~isaaclab_tasks.utils.preset_target.PresetTarget.all_legacy_aliases`
  instead of a local literal dict.

Fixed
^^^^^

* Fixed ``AttributeError: 'NoneType' object has no attribute 'shape'`` raised
  when instantiating skrl PPO models for the ``Isaac-TrackPositionNoObstacles-ARL-Robot-1-*``
  and ``Isaac-Navigation-3DObstacles-ARL-Robot-1-*`` tasks. The drone-ARL skrl
  configs used ``input: STATES`` for both policy and value networks, which
  skrl 2.0 resolves against ``state_space`` (``None`` for single-agent
  environments). Updated the configs to use ``input: OBSERVATIONS`` to match
  the rest of the single-agent skrl configs in IsaacLab.


1.6.0 (2026-05-14)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added Newton backend support for the multi-agent
  ``Isaac-Shadow-Hand-Over-Direct-v0`` (MAPPO/IPPO) env. Mirrors the
  single-agent Shadow Hand Newton port: per-hand
  :class:`~isaaclab.actuators.ImplicitActuatorCfg`,
  ``shadow_hand_instanceable_newton.usd``, per-backend
  :class:`~isaaclab_tasks.utils.PresetCfg` wrappers for sim physics, the
  hand-over object (``RigidObjectCfg`` on both backends, dropping
  PhysX-only knobs on Newton), and the two robot configs. Selectable via
  ``--preset newton`` / Hydra preset resolution; PhysX behavior unchanged.
  Migration details (Newton-side actuator gain overrides for ``fingers``
  and ``distal_passive``, and the ``ccd_iterations`` bump for multi-finger
  contacts) live in
  ``source/isaaclab_tasks/isaaclab_tasks/direct/shadow_hand_over/shadow_hand_over_env_cfg.py``.

Changed
^^^^^^^

* Removed the ``self.sim.physics = PhysxCfg(...)`` overrides from
  ``Isaac-Reach-Franka-{IK-Abs,IK-Rel,OSC}-v0`` env configs so they
  inherit the parent ``ReachPhysicsCfg`` preset. Selecting
  ``presets=newton`` now picks ``NewtonCfg``; the previous
  ``bounce_threshold_velocity=0.2`` PhysX behavior is preserved as
  the default in ``ReachPhysicsCfg``. Direct-workflow callers in
  ``automate``, ``factory``, and the deploy MDP events module were
  migrated to the new
  :class:`~isaaclab.assets.BaseArticulationData` properties
  (:attr:`body_link_jacobian_w`, :attr:`mass_matrix`).
* Changed RSL-RL task agent configs to use ``actor`` and ``critic`` model
  configs with distribution configs instead of deprecated ``policy`` configs.

Fixed
^^^^^

* Fixed ``Isaac-Navigation-3DObstacles-ARL-Robot-1-v0`` config load
  raising ``TypeError: only 0-dimensional arrays can be converted to
  Python scalars`` under NumPy 2.0+. The wall-color sampling now
  requests a scalar from :func:`numpy.random.randint` instead of a
  shape-``(1,)`` array.
* Fixed ``make current-docs`` failing to import
  :mod:`isaaclab_mimic.datagen` because the ``assemble_trocar`` robot
  config evaluated ``np.pi`` at module scope, which raised
  ``TypeError`` under Sphinx's mocked ``numpy``. Switched the constant
  factors to :data:`math.pi`.


1.5.38 (2026-05-13)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added Newton MJWarp physics preset support and mesh-based heterogeneous
  object spawning for Dexsuite manipulation environments.


1.5.37 (2026-05-12)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``Isaac-Assemble-Trocar-G129-Dex3-v0`` and
  ``Isaac-Assemble-Trocar-G129-Dex3-Eval-v0`` manipulation tasks: a Unitree G1
  29-DOF humanoid with Dex3 hands assembles a trocar from a tray, trained via
  RL post-training of a VLA model using RLinf.


1.5.36 (2026-05-09)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added explicit GR1T2 and Unitree G1 pick-place robot link pose and velocity
  MDP helpers as replacements for packed robot link state observations.
* Added the ``ovphysx`` physics preset to the cartpole camera presets task.

Changed
^^^^^^^

* Changed Dexsuite orientation tracking rewards to read root link orientation
  directly instead of slicing packed root state tensors.
* Updated task camera configs and environments to use
  :class:`~isaaclab.sensors.CameraCfg` and :class:`~isaaclab.sensors.Camera`
  instead of deprecated tiled-camera aliases.
* Updated task state and write call sites to use explicit state properties and
  indexed simulation write APIs.

Deprecated
^^^^^^^^^^

* Deprecated
  :func:`~isaaclab_tasks.manager_based.manipulation.pick_place.mdp.observations.get_all_robot_link_state`
  in favor of
  :func:`~isaaclab_tasks.manager_based.manipulation.pick_place.mdp.observations.get_all_robot_link_pose`
  and
  :func:`~isaaclab_tasks.manager_based.manipulation.pick_place.mdp.observations.get_all_robot_link_velocity`.


1.5.35 (2026-05-08)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added LEAPP-compatible policy deployment tutorials and tracing-compatible task
  observation helpers for exported policy workflows.
* Added Newton rough terrain support for the G1 biped locomotion velocity
  env. The only engine-specific change is a ~1.7x ``max_iterations`` preset on
  :class:`~isaaclab_tasks.manager_based.locomotion.velocity.config.g1.agents.rsl_rl_ppo_cfg.G1RoughPPORunnerCfg`
  (Newton = 5000, PhysX = 3000). PhysX saturates near iter 3000 on both
  reward (≈ +18) and episode length (≈ 980) and does not meaningfully
  improve further; Newton reaches the same (reward, ep_len) quality at
  iter 5000. The iteration budget is bumped rather than tuning physics
  or reward terms.
* Added legacy ``teleop_devices`` configuration (``OpenXRDeviceCfg``,
  ``ManusViveCfg``, ``GR1T2RetargeterCfg``) to
  :class:`~isaaclab_tasks.manager_based.manipulation.pick_place.pickplace_gr1t2_env_cfg.PickPlaceGR1T2EnvCfg`
  alongside the existing ``isaac_teleop`` pipeline, enabling CI validation
  via ``--teleop_device=handtracking``.

Changed
^^^^^^^

* Updated classic Ant/Humanoid manager-based environments and direct in-hand
  manipulation environments to read body incoming wrenches from
  :class:`~isaaclab.sensors.JointWrenchSensor` instead of
  ``ArticulationData.body_incoming_joint_wrench_b``. Add a
  :class:`~isaaclab.sensors.JointWrenchSensorCfg` to the scene and pass its
  :class:`~isaaclab.managers.SceneEntityCfg` as ``sensor_cfg``. The classic
  Ant/Humanoid Newton presets now use the same wrench observations as PhysX.
* **Breaking:** Renamed the Newton-backend solver presets to a ``newton_``
  prefix so they group together in autocomplete and read distinctly from the
  Newton backend label, package, and visualizer. The change is shimmed by
  deprecation aliases (see ``Deprecated`` below), but workflows that iterate
  ``__dataclass_fields__`` directly or treat :exc:`FutureWarning` as an error
  will need updates. Migration: rename the field in any
  :class:`~isaaclab_tasks.utils.hydra.PresetCfg` subclass and update CLI
  invocations (``presets=...`` and ``env.<path>=...``):

  - ``newton`` -> ``newton_mjwarp``
  - ``kamino`` -> ``newton_kamino``

Deprecated
^^^^^^^^^^

* Deprecated the legacy ``newton`` and ``kamino`` preset names. They still
  resolve to ``newton_mjwarp`` and ``newton_kamino`` respectively but emit a
  :exc:`FutureWarning` and will be removed in a future release. Update CLI
  overrides (``presets=newton`` -> ``presets=newton_mjwarp``;
  ``presets=kamino`` -> ``presets=newton_kamino``) and any
  :class:`~isaaclab_tasks.utils.hydra.PresetCfg` field declarations
  (``newton: NewtonCfg = ...`` -> ``newton_mjwarp: NewtonCfg = ...``).


1.5.34 (2026-04-30)
~~~~~~~~~~~~~~~~~~~
Added
^^^^^

* Added Flexiv Rizon 4s gear assembly environment with Grav parallel gripper, including
  training, ROS inference, and deterministic play/debug configurations.
* Added EE-grasp keypoint reward terms (``keypoint_ee_grasp_error``, ``keypoint_ee_grasp_error_exp``)
  for tracking end-effector alignment with the grasp-corrected pose.
* Added quaternion noise model (``ResetSampledQuaternionNoiseModelCfg``) for Rizon 4s
  gear shaft orientation observations.

Fixed
^^^^^

* Fixed quaternion w-component indexing in gear assembly observation functions to match XYZW convention.


1.5.33 (2026-04-30)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Re-enabled ``add_base_mass`` randomization on H1 and Cassie in their
  rough-terrain configs (previously ``= None`` per the pre-existing biped
  convention). H1 uses the shared log-uniform scale default from
  ``EventsCfg``; Cassie overrides to ``(1.0, 1.25)`` asymmetric heavier-bias
  (never lighter than nominal). Symmetric ±25% regressed Cassie reward by
  40% vs disabled due to closed-loop Achilles coupling destabilizing on
  lighter pelvis mass; ``(1.0, 1.25)`` recovers to 90% of the
  mass-rand-disabled baseline while retaining the domain-randomization
  benefit.


1.5.32 (2026-04-30)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Refactored rendering correctness tests under ``source/isaaclab_tasks/test/``: shared ``rendering_test_utils.py``,
  split ``test_rendering_*`` modules (cartpole, Dexsuite Kuka Allegro lift, shadow hand) with ``*_kitless`` variants,
  and Newton + OVRTX golden images. Newton + ``ovrtx_renderer`` test cases remain skipped on GitHub Actions temporarily
  until they can run on GitHub Actions.


1.5.31 (2026-04-29)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added benchmark extraction for ``Metrics/success_rate`` and survival
  success logging for direct cartpole camera environments.


1.5.30 (2026-04-28)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added Kamino solver physics presets to direct and manager-based environment
  configs: cartpole and ant.

Changed
^^^^^^^

* Updated skrl agent configuration files to support skrl 2.0.


1.5.29 (2026-04-27)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Enabled Newton rough-terrain locomotion training on the remaining
  quadrupeds (Go1, Go2, A1, Anymal-B, Anymal-C), bipeds (H1, Cassie),
  Digit, and G1 on top of Octi's Anymal-D work cherry-picked from
  PR #5225.
* Hoisted the per-env Anymal-D ``RoughPhysicsCfg`` (MJWarp solver +
  collision pipeline) into the shared
  :class:`~isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg.LocomotionVelocityRoughEnvCfg`
  so every rough-terrain env inherits identical physics. The shared
  preset opts in to ``default_shape_cfg=NewtonShapeCfg(margin=0.01)``,
  which is the single most important Newton setting for rough terrain.
* Added Go1 Newton-only leg armature preset to improve rough-terrain
  training stability on lightweight quadrupeds.

Changed
^^^^^^^

* Replaced the additive ``(-5, 5)`` kg default on
  ``EventsCfg.add_base_mass`` with a multiplicative ``(1/1.25, 1.25)``
  log-uniform scale (``operation="scale"``,
  ``distribution="log_uniform"``). Scale-invariant across robot sizes
  with geometric mean 1.0; removes the need for per-robot
  ``(-1.0, 3.0)`` additive overrides on A1/Go1/Go2.


1.5.28 (2026-04-27)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated stack-event utilities to enable optional extensions via
  ``isaacsim.core.experimental.utils.app.enable_extension`` (non-deprecated Isaac Sim path).


1.5.27 (2026-04-27)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Refactored Franka cube-stack manager-based environment configs (IK-relative, visuomotor, and joint-position
  variants under ``stack/config/franka/``) to build on :class:`~isaaclab_tasks.manager_based.manipulation.stack.stack_env_cfg.StackEnvCfg`,
  including explicit cube spawns with semantic tags, gripper actions where applicable, end-effector
  :class:`~isaaclab.sensors.frame_transformer.frame_transformer_cfg.FrameTransformerCfg`, and default Franka poses
  via articulation ``InitialStateCfg`` instead of a reset-time default-pose event.
* Changed GR1T2 and Unitree G1 Inspire pick-place environment configs to define ``idle_action`` as a plain Python
  sequence instead of ``torch.tensor``, dropping the ``torch`` import from those modules.


1.5.26 (2026-04-27)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Migrated golden images ``source/isaaclab_tasks/test/golden_images/**/*.png`` to Git LFS.


1.5.25 (2026-04-23)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Migrated all data property accesses from ``wp.to_torch(data.property)`` to
  ``data.property.torch`` to match the new :class:`~isaaclab.utils.warp.ProxyArray`
  return type introduced in ``isaaclab`` 4.6.13.


1.5.24 (2026-04-22)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated locomotion :class:`~isaaclab.sensors.ray_caster.ray_caster_cfg.RayCasterCfg`
  height-scanner defaults to spawn a ``raycaster`` Xform child under the robot attachment link
  (using :class:`~isaaclab.sim.spawners.sensors.sensors_cfg.RayCasterXformCfg`) so the sensor
  works with Newton site-based :class:`~isaaclab.sim.views.FrameView` tracking.
* Updated all sensor configurations to use :class:`~isaaclab.sim.views.FrameView` instead of
  the deprecated ``XformPrimView``.


1.5.23 (2026-04-21)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Refreshed Newton Warp renderer golden images for Dexsuite Kuka-Allegro environment case in
  ``test_rendering_correctness`` because Newton Warp renderer honors visibility of prims now.


1.5.22 (2026-04-20)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed rendering correctness tests to use a shared environment seed constant, pass ``seed`` into
  :meth:`gymnasium.Env.reset`, and aggregate per-data-type validation failures into a single
  ``pytest.fail`` message in ``test_rendering_correctness``.
* Refreshed Newton Warp renderer golden images in ``test_rendering_correctness`` so image baselines match the current
  camera output after Newton shape color alignment and the clear background color change.

1.5.21 (2026-04-13)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Replaced ``resolve_preset_defaults`` with :func:`~isaaclab_tasks.utils.hydra.resolve_presets`
  which resolves all presets in one pass with CLI selection support.

Added
^^^^^

* Unknown preset names now raise ``ValueError`` with a grouped listing of all
  available presets and the config paths they affect.

Fixed
^^^^^

* Fixed presets inside dict-valued alternatives and ``PresetCfg(default=None)``
  not being discovered or resolved, causing wrong defaults in deeply nested configs.
* Unresolvable ``PresetCfg`` (no ``default``, no matching selection) now raises
  ``ValueError`` instead of silently lingering in the config tree.


1.5.20 (2026-04-06)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Change Franka visuomotor and GR1T2 nut pouring environments to use TiledCamera.


1.5.19 (2026-04-06)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Aligned :class:`~isaaclab_tasks.manager_based.manipulation.deploy.reach.config.rizon_4s.ros_inference_env_cfg.Rizon4sReachROSInferenceEnvCfg`
  with the Flexiv Rizon 4s mount and workspace at NVIDIA Hubble Lab.


1.5.18 (2026-04-02)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Set semantic tags on the in-hand object in :class:`~isaaclab_tasks.direct.shadow_hand.shadow_hand_env_cfg.ObjectCfg`
  so the object receives the same semantic labels for the Newton and PhysX backends.


1.5.17 (2026-03-30)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :func:`~isaaclab_tasks.utils.hydra.apply_overrides` raising a false
  conflict error when two global presets resolve to the same value for a path
  (e.g. ``newton`` aliased to ``cube``).


1.5.16 (2026-03-24)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :func:`~isaaclab_tasks.utils.hydra.collect_presets` not discovering
  presets inside nested dicts (e.g. ``EventTerm.params.terms.*.params``).


1.5.15 (2026-03-25)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added semantic segmentation to preset data types for the Cartpole Camera environment.
* Added semantic segmentation to preset data types for the Shadow Hand environment.
* Added semantic_segmentation64 to preset data types for for the Dexsuite Kuka-Allegro environment.
* Added ``Isaac-Deploy-Reach-Rizon4s-ROS`` environments.

1.5.13 (2026-03-18)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added consistency validation to the camera outputs in ``test_rendering_correctness.py``.


1.5.12 (2026-03-16)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Increased ``max_iterations`` from 200 to 300 for ``Isaac-Dexsuite-Kuka-Allegro-Lift-v0``
  in the benchmarking configuration to allow sufficient training time for convergence.


1.5.11 (2026-03-13)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Simplified the Hydra preset system by removing the dict-style ``presets = {...}``
  attribute in favor of :class:`~isaaclab_tasks.utils.hydra.PresetCfg` subclasses
  and the new :func:`~isaaclab_tasks.utils.hydra.preset` factory for inline scalar
  overrides.


1.5.10 (2026-03-12)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``test_rendering_correctness.py`` to validate rendering correctness of the environments.


1.5.9 (2026-03-10)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ``FileNotFoundError`` for Dexsuite environments by removing stale
  ``rl_games_cfg_entry_point`` from gym registrations. Benchmark config updated
  to use RSL-RL.


1.5.8 (2026-03-10)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``validate_config`` overrides to :class:`ShadowHandVisionEnvCfg` and
  :class:`DexsuiteReorientEnvCfg` to catch invalid preset combinations early
  (e.g. Warp renderer with unsupported data types, Newton physics with
  multi-asset spawning).

Changed
^^^^^^^

* Moved :class:`ShadowHandVisionEnvCfg` validation logic from the env constructor
  into :meth:`~ShadowHandVisionEnvCfg.validate_config`, leveraging the new
  ``configclass`` validation hook.


1.5.7 (2026-03-10)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Marked ``physx-warp-rgb`` and ``physx-warp-depth`` Shadow Hand vision preset
  render tests as expected failures. The standard Shadow Hand USD contains PhysX
  tendon schemas that Newton's ``ModelBuilder`` cannot parse.


1.5.6 (2026-03-10)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Simplified Dexsuite gravity randomization to use the unified
  :class:`~isaaclab.envs.mdp.randomize_physics_scene_gravity` term, removing the
  backend-specific ``GravityRandomizationCfg`` preset.

Added
^^^^^

* Added Dexsuite multi-hand dexterous manipulation environments with Kuka Allegro configurations for lift and
  reorientation tasks.


1.5.5 (2026-03-07)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Simplified all task MDP ``__init__.py`` files to call ``lazy_export()`` without
  arguments. Fallback packages are now inferred from ``__init__.pyi`` stubs.

Added
^^^^^

* Added ``from isaaclab.envs.mdp import *`` wildcard re-exports to all task MDP
  ``__init__.pyi`` stubs, fixing broken type hints for base MDP symbols.

* Added ``test_lazy_export_stubs.py`` to enforce that ``lazy_export()`` is called
  without arguments across the codebase.


1.5.4 (2026-03-08)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :file:`test/test_environments_newton.py` — an end-to-end CI test that auto-discovers
  all environments with a ``newton`` physics preset and runs 100 random-action steps against each.

* Added :func:`~isaaclab_tasks.utils.parse_cfg.apply_named_preset` helper that walks the full
  configuration tree and applies a named preset (e.g. ``'newton'``) to every preset-wrapper
  field, replacing the default-resolved value. This enables Newton preset overrides for all
  scene fields (e.g. ``scene.contact_forces``) when running tests outside the Hydra pipeline.

* Added Newton physics presets and compatibility fixes to locomotion, reach, Franka cabinet,
  allegro-hand, and shadow-hand environments: replaced unsupported ``ls_iterations`` /
  ``ls_parallel`` solver fields with Newton-compatible settings, and added a per-preset
  :class:`~isaaclab_tasks.manager_based.manipulation.reach.reach_env_cfg.TableCfg` using box
  geometry instead of a USD asset for Newton compatibility.

* Added :class:`~isaaclab_tasks.manager_based.manipulation.cabinet.cabinet_env_cfg.CabinetSimCfg`
  preset to the cabinet environment, replacing the physics-only preset with a full simulation
  config preset so the Newton backend can run at a finer timestep (``dt=1/600``) while PhysX
  keeps its default (``dt=1/60``).

* Added backend-specific ``joint_gears`` to ant and humanoid direct environments. Newton and
  PhysX joint orderings differ, so each backend now has its own gear ratio list resolved at
  env init.


1.5.3 (2026-03-06)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :class:`~isaaclab.envs.mdp.noise.NoiseModelWithAdditiveBias` shape mismatch in Newton
  environment tests. :func:`~isaaclab_tasks.utils.parse_cfg.apply_named_preset` previously
  replaced ``scene`` with the preset's default ``num_envs`` (e.g. 8192), overwriting the
  test-requested value (e.g. 2). The ``_bias`` tensor was then allocated with 8192 rows while
  action data only had 2, causing a ``RuntimeError`` on addition. The fix re-applies the
  caller's ``num_envs`` after preset application.

* Fixed in-hand manipulation goal orientation: the quaternion imaginary-component clamping used
  the wrong slice (``[1:4]`` instead of ``[0:3]``), causing incorrect goal distance computation
  in the Newton preset.

* Fixed Franka cabinet direct-env initialization orientation.

Changed
^^^^^^^

* Renamed ``EventCfg`` to :class:`~isaaclab_tasks.direct.shadow_hand.shadow_hand_env_cfg.NewtonEventCfg`
  in the Shadow Hand env config. The new name makes explicit that this preset covers only
  Newton-compatible randomizations (joint gains, joint position limits, object mass, gravity).
  Material and fixed-tendon randomization remain exclusively in
  :class:`~isaaclab_tasks.direct.shadow_hand.shadow_hand_env_cfg.PhysxEventCfg`.

1.5.2 (2026-03-05)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab_tasks.utils.sim_launcher.compute_kit_requirements` to expose the Kit
  decision logic for testing (e.g. preset resolution: ``presets=newton,ovrtx_renderer`` →
  ``needs_kit=False``).

* Added :file:`test_preset_kit_decision.py` — beginner-friendly unit tests that verify
  preset resolution and Kit decision.


1.5.1 (2026-03-03)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Resolved :class:`~isaaclab_tasks.utils.PresetCfg` fields (e.g. physics) to their default values
  in :func:`~isaaclab_tasks.utils.parse_env_cfg` so environments created via ``gym.make()`` outside
  the Hydra pipeline no longer fail with ``AttributeError: 'XxxPhysicsCfg' object has no attribute 'class_type'``.


1.5.0 (2026-03-02)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_tasks.utils.PresetCfg` base class — a ``@configclass`` whose typed
  fields represent named configuration variants (e.g. ``default``, ``physx``, ``newton``).
  The active variant is selected at launch with ``presets=<name>`` via the Hydra CLI, enabling
  a single environment config to support multiple physics backends.

* Added Newton backend support (via ``PresetCfg``) to the following environments:

  * **Direct RL**: Cartpole (camera), Ant, Humanoid
  * **Manager-based classic**: Ant, Humanoid
  * **Manager-based locomotion velocity**: A1, AnymalB, AnymalC, AnymalD, Cassie, G1,
    Go1, Go2, H1, Spot (flat and rough configs)
  * **Manager-based manipulation reach**: Franka and UR10 reach
  * **Dexsuite**: Kuka Allegro Lift


1.4.0 (2026-03-02)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``sim_launcher`` module with ``add_launcher_args`` and ``launch_simulation`` utilities
  that auto-detect the physics backend (Newton vs Kit/PhysX) from the env config and launch the
  appropriate simulation runtime. Training and play scripts no longer need to import ``AppLauncher``
  directly.


1.3.0 (2026-02-26)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Migrated all direct and manager-based task environments to use new ``_index`` write/set
  APIs with keyword-only arguments.


1.2.0 (2026-02-25)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Split environment configuration from implementation for the following direct RL task environments.
  Each environment now has a dedicated ``*_env_cfg.py`` file containing only the configuration dataclass,
  keeping ``__init__.py`` imports cfg-only and leaving the implementation file free of cfg dependencies:

* Added strict ``TYPE_CHECKING`` guards across MDP modules (observations, rewards, terminations,
  curriculums, events) so that heavy simulation-backend imports (``pxr``, ``omni``, ``carb``,
  ``scipy``) are not triggered when task configs are loaded without a running simulator.


1.1.2 (2026-02-25)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Set replicate physics to False for GR1T2 and G1 environments.


1.1.1 (2026-02-23)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Update stack and pick place environments to use warp data and fix quaternion ordering.


1.1.0 (2026-02-13)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated all task environments to wrap warp data property accesses with ``wp.to_torch()``
  for compatibility with the new warp backend. This includes direct RL environments
  and all manager-based MDP functions (actions, observations, rewards, terminations,
  commands, events, and curriculums).


1.0.0 (2026-01-30)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated all task environments to use the new ``root_view`` property instead of the deprecated
  ``root_physx_view`` property. This includes the following environments:

  * AutoMate Assembly and Disassembly environments
  * Factory environments
  * FORGE environments
  * Inhand manipulation environments
  * Quadcopter environments
  * Shadow Hand environments


0.12.0 (2026-01-30)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the quaternion ordering to match warp, PhysX, and Newton native XYZW quaternion ordering.


0.11.15 (2026-03-07)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``Isaac-Stack-Cube-RedGreen-Franka-IK-Rel-v0``, ``Isaac-Stack-Cube-RedGreenBlue-Franka-IK-Rel-v0``,
  ``Isaac-Stack-Cube-BlueGreen-Franka-IK-Rel-v0``, and ``Isaac-Stack-Cube-BlueGreenRed-Franka-IK-Rel-v0`` environments.


0.11.14 (2026-02-27)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Refactored automation scripts (``run_w_id.py`` and ``run_disassembly_w_id.py``) to use list-based command execution
  via ``subprocess.run``. This avoids potential command injection risks by disabling shell execution and
  properly handling environment variables.


0.11.13 (2026-02-04)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed incorrect hardcoded joint index for ``drawer_top_joint`` in
  :class:`~isaaclab_tasks.direct.franka_cabinet.FrankaCabinetEnv`. The drawer joint
  index is now dynamically resolved using ``find_joints()`` at start, instead of assuming
  index 3, which caused incorrect rewards and termination conditions.


0.11.12 (2025-12-16)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``Isaac-Deploy-GearAssembly`` environments.


0.11.11 (2025-12-16)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added reaching task environments for OpenArm unimanual robot:
  * :class:`OpenArmReachEnvCfg`; Gym ID ``Isaac-Reach-OpenArm-v0``.
  * :class:`OpenArmReachEnvCfg_PLAY`; Gym ID ``Isaac-Reach-OpenArm-Play-v0``.
* Added lifting a cube task environments for OpenArm unimanual robot:
  * :class:`OpenArmCubeLiftEnvCfg`; Gym ID ``Isaac-Lift-Cube-OpenArm-v0``.
  * :class:`OpenArmCubeLiftEnvCfg_PLAY`; Gym ID ``Isaac-Lift-Cube-OpenArm-Play-v0``.
* Added opening a drawer task environments for OpenArm unimanual robot:
  * :class:`OpenArmCabinetEnvCfg`; Gym ID ``Isaac-Open-Drawer-OpenArm-v0``.
  * :class:`OpenArmCabinetEnvCfg_PLAY`; Gym ID ``Isaac-Open-Drawer-OpenArm-Play-v0``.
* Added reaching task environments for OpenArm bimanual robot:
  * :class:`OpenArmReachEnvCfg`; Gym ID ``Isaac-Reach-OpenArm-Bi-v0``.
  * :class:`OpenArmReachEnvCfg_PLAY`; Gym ID ``Isaac-Reach-OpenArm-Bi-Play-v0``.


0.11.10 (2025-12-13)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added obs_groups to the RSL-RL PPO agent configuration for the ``Isaac-Reach-UR10e-v0`` environment.
* Changed self.state_space to 19 in the ``Isaac-Reach-UR10e-ROS-Inference-v0`` environment.


0.11.9 (2025-11-10)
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


0.11.8 (2025-11-06)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed to use of ``num_rerenders_on_reset`` and ``DLAA`` in visuomotor imitation learning environments.


0.11.7 (2025-10-22)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Ensured all imports follows the string import style instead of direct import of environment.


0.11.6 (2025-10-23)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Refined further the anchor position for the XR anchor in the world frame for the G1 robot tasks.


0.11.5 (2025-10-22)
~~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed scikit-learn dependency because we are no longer using this package.


0.11.4 (2025-10-20)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Fixed the anchor position for the XR anchor in the world frame for the G1 robot tasks.


0.11.3 (2025-10-15)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed how the Sim rendering settings are modified by the Cosmos-Mimic env cfg.


0.11.2 (2025-10-10)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added OpenXRteleoperation devices to the Galbot stack environments.


0.11.1 (2025-09-24)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added dextrous lifting pbt configuration example cfg for rl_games.


0.11.0 (2025-09-07)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added dextrous lifting and dextrous reorientation manipulation rl environments.


0.10.51 (2025-09-08)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added SkillGen-specific cube stacking environments:
  * :class:`FrankaCubeStackSkillgenEnvCfg`; Gym ID ``Isaac-Stack-Cube-Franka-IK-Rel-Skillgen-v0``.
* Added bin cube stacking environment for SkillGen/Mimic:
  * :class:`FrankaBinStackEnvCfg`; Gym ID ``Isaac-Stack-Cube-Bin-Franka-IK-Rel-Mimic-v0``.


0.10.50 (2025-09-05)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added stacking environments for Galbot with suction grippers.


0.10.49 (2025-09-05)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added suction gripper stacking environments with UR10 that can be used with teleoperation.


0.10.48 (2025-09-03)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``Isaac-Deploy-Reach-UR10e-v0`` environment.


0.10.47 (2025-07-25)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* New ``Isaac-PickPlace-GR1T2-WaistEnabled-Abs-v0`` environment that enables the waist degrees-of-freedom for the GR1T2 robot.


Changed
^^^^^^^

* Updated pink inverse kinematics controller configuration for the following tasks (``Isaac-PickPlace-GR1T2``, ``Isaac-NutPour-GR1T2``, ``Isaac-ExhaustPipe-GR1T2``)
  to increase end-effector tracking accuracy and speed. Also added a null-space regularizer that enables turning on of waist degrees-of-freedom without
  the robot control drifting to a bending posture.
* Tuned the pink inverse kinematics controller and joint PD controllers for the following tasks (``Isaac-PickPlace-GR1T2``, ``Isaac-NutPour-GR1T2``, ``Isaac-ExhaustPipe-GR1T2``)
  to improve the end-effector tracking accuracy and speed. Achieving position and orientation accuracy test within **(2 mm, 1 degree)**.


0.10.46 (2025-08-16)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added symmetry data augmentation example with RSL-RL for cartpole and anymal locomotion environments.
* Added :attr:`--agent` to RL workflow scripts to allow switching between different configurations.


0.10.45 (2025-07-16)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``from __future__ import annotations`` to isaaclab_tasks files to fix Sphinx
  doc warnings for IsaacLab Mimic docs.


0.10.44 (2025-07-16)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``Isaac-Forge-PegInsert-Direct-v0``, ``Isaac-Forge-GearMesh-Direct-v0``,
  and ``Isaac-Forge-NutThread-Direct-v0`` environments as direct RL envs. These
  environments extend ``Isaac-Factory-*-v0`` with force sensing, an excessive force
  penalty, dynamics randomization, and success prediction.


0.10.43 (2025-07-24)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed un-set camera observations in the ``Isaac-Stack-Cube-Instance-Randomize-Franka-v0`` environment.


0.10.42 (2025-07-11)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Organized environment unit tests


0.10.41 (2025-07-01)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the rendering settings used for the Mimic-Cosmos pipeline.


0.10.40 (2025-06-26)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Relaxed upper range pin for protobuf python dependency for more permissive installation.


0.10.39 (2025-05-22)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed redundant body_names assignment in rough_env_cfg.py for H1 robot.


0.10.38 (2025-06-16)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Show available RL library configs on error message when an entry point key is not available for a given task.


0.10.37 (2025-05-15)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``Isaac-Assembly-Direct-v0`` environment as a direct RL env that
  implements assembly tasks to insert pegs into their corresponding sockets.


0.10.36 (2025-05-21)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added unit tests for benchmarking environments with configurable settings. Output KPI payloads
  can be pushed to a visualization dashboard to track improvements or regressions.


0.10.35 (2025-05-21)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``Isaac-Stack-Cube-Franka-IK-Rel-Visuomotor-Cosmos-v0`` stacking environment with multi-modality camera inputs at higher resolution.

Changed
^^^^^^^

* Updated the ``Isaac-Stack-Cube-Franka-IK-Rel-Visuomotor-v0`` stacking environment to support visual domain randomization events during model evaluation.
* Made the task termination condition for the stacking task more strict.


0.10.34 (2025-05-22)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed ``Isaac-PickPlace-GR1T2-Abs-v0`` object asset to a steering wheel.


0.10.33 (2025-05-12)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Increase ``Isaac-PickPlace-GR1T2-Abs-v0`` sim dt to 120Hz for improved stability.
* Fix object initial state in ``Isaac-PickPlace-GR1T2-Abs-v0`` to be above the table.


0.10.32 (2025-05-01)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added new GR1 tasks (``Isaac-NutPour-GR1T2-Pink-IK-Abs-v0``, and ``Isaac-ExhaustPipe-GR1T2-Pink-IK-Abs-v0``).


0.10.31 (2025-04-02)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Adds an idle action parameter to the ``Isaac-PickPlace-GR1T2-Abs-v0`` environment configuration.


0.10.30 (2025-03-25)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed environment test failure for ``Isaac-Stack-Cube-Franka-IK-Rel-Blueprint-v0``.


0.10.29 (2025-03-18)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added Gymnasium spaces showcase tasks (``Isaac-Cartpole-Showcase-*-Direct-v0``, and ``Isaac-Cartpole-Camera-Showcase-*-Direct-v0``).


0.10.28 (2025-03-19)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated the ``Isaac-PickPlace-GR1T2-Abs-v0`` environment with auto termination when the object falls off the table
  and refined the success criteria to be more accurate.


0.10.27 (2025-03-13)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Blacklisted pick_place task from being imported automatically by isaaclab_tasks. It now has to be imported
  manually by the script due to dependencies on the pinocchio import.


0.10.26 (2025-03-10)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the ``Isaac-PickPlace-GR1T2-Abs-v0`` environment that implements a humanoid arm picking and placing a steering wheel task using the PinkIKController.


0.10.25 (2025-03-06)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^^^

* Added ``Isaac-Stack-Cube-Franka-IK-Rel-Blueprint-v0`` stacking environment with camera inputs.


0.10.24 (2025-02-13)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Set ``Isaac-Stack-Cube-Franka-IK-Rel-v0`` to use sim parameters from base ``StackEnvCfg``, improving simulation stability.


0.10.23 (2025-02-11)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the inconsistent object pos observations in the ``Isaac-Stack-Cube-Franka`` environment when using parallel envs by
  subtracting out the env origin from each object pos observation.


0.10.22 (2025-01-14)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``Isaac-Humanoid-AMP-Dance-Direct-v0``, ``Isaac-Humanoid-AMP-Run-Direct-v0`` and ``Isaac-Humanoid-AMP-Walk-Direct-v0``
  environments as a direct RL env that implements the Humanoid AMP task.


0.10.21 (2025-01-03)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the reset of the actions in the function overriding of the low level observations of :class:`isaaclab_tasks.manager_based.navigation.mdp.PreTrainedPolicyAction`.


0.10.20 (2024-12-17)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the configuration of
  :class:`isaaclab.envs.mdp.actions.OperationalSpaceControllerAction`
  inside the ``Isaac-Reach-Franka-OSC-v0`` environment to enable nullspace control.


0.10.19 (2024-12-17)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :meth:`isaaclab_tasks.manager_based.manipulation.stack.mdp.ee_frame_pos` to output
  ``ee_frame_pos`` with respect to the environment's origin.


0.10.18 (2024-12-16)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``Factory-Direct-v0`` environment as a direct RL env that
  implements contact-rich manipulation tasks including peg insertion,
  gear meshing, and nut threading.


0.10.17 (2024-12-16)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``Isaac-Reach-Franka-OSC-v0`` and ``Isaac-Reach-Franka-OSC-Play-v0``
  variations of the manager based reach environment that uses
  :class:`isaaclab.envs.mdp.actions.OperationalSpaceControllerAction`.


0.10.16 (2024-12-03)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``Isaac-Stack-Cube-Franka-IK-Rel-v0`` and ``Isaac-Stack-Cube-Instance-Randomize-Franka-IK-Rel-v0`` environments
  as manager-based RL envs that implement a three cube stacking task.


0.10.15 (2024-10-30)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Defined the Gymnasium task entry points with configuration strings instead of class types.
  This avoids unnecessary imports and improves the load types.
* Blacklisted ``mdp`` directories during the recursive module search.


0.10.14 (2024-10-28)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed manager-based vision cartpole environment names from Isaac-Cartpole-RGB-Camera-v0
  and Isaac-Cartpole-Depth-Camera-v0 to Isaac-Cartpole-RGB-v0 and Isaac-Cartpole-Depth-v0

0.10.13 (2024-10-28)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added feature extracted observation cartpole examples.


0.10.12 (2024-10-25)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed issues with defining Gymnasium spaces in Direct workflows due to Hydra/OmegaConf limitations with non-primitive types.


0.10.11 (2024-10-22)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Sets curriculum and commands to None in manager-based environment configurations when not needed.
  Earlier, this was done by making an empty configuration object, which is now unnecessary.


0.10.10 (2024-10-22)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the wrong selection of body id's in the :meth:`isaaclab_tasks.manager_based.locomotion.velocity.mdp.rewards.feet_slide`
  reward function. This makes sure the right IDs are selected for the bodies.


0.10.9 (2024-10-01)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed ``Isaac-Stack-Cube-Franka-IK-Rel-v0`` to align with Robosuite stacking env.


0.10.8 (2024-09-25)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``Isaac-Stack-Cube-Franka-IK-Rel-v0`` environment as a manager-based RL env that implements a three cube stacking task.


0.10.7 (2024-10-02)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Replace deprecated :attr:`num_observations`, :attr:`num_actions` and :attr:`num_states` in single-agent direct tasks
  by :attr:`observation_space`, :attr:`action_space` and :attr:`state_space` respectively.
* Replace deprecated :attr:`num_observations`, :attr:`num_actions` and :attr:`num_states` in multi-agent direct tasks
  by :attr:`observation_spaces`, :attr:`action_spaces` and :attr:`state_space` respectively.


0.10.6 (2024-09-25)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``Isaac-Cartpole-RGB-Camera-v0`` and ``Isaac-Cartpole-Depth-Camera-v0``
  manager based camera cartpole environments.


0.10.5 (2024-09-11)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated the skrl RL library integration to the latest release (skrl-v1.3.0)


0.10.4 (2024-09-10)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``Isaac-Repose-Cube-Shadow-Vision-Direct-v0`` environment with heterogeneous proprioception and vision observations.


0.10.3 (2024-09-05)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added environment config flag ``rerender_on_reset`` to allow updating sensor data after a reset.


0.10.2 (2024-08-23)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``Isaac-Shadow-Hand-Over-Direct-v0`` multi-agent environment


0.10.1 (2024-08-21)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``Isaac-Cart-Double-Pendulum-Direct-v0`` multi-agent environment

Changed
^^^^^^^

* Update skrl wrapper to support multi-agent environments.


0.10.0 (2024-08-14)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added support for the Hydra configuration system to all the train scripts. As a result, parameters of the environment
  and the agent can be modified using command line arguments, for example ``env.actions.joint_effort.scale=10``.


0.9.0 (2024-08-05)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Replaced the command line input ``--cpu`` with ``--device`` in the train and play scripts. Running on cpu is
  supported by passing ``--device cpu``. Running on a specific gpu is now supported by passing ``--device cuda:<device_id>``,
  where ``<device_id>`` is the id of the GPU to use, for example ``--device cuda:0``.


0.8.2 (2024-08-02)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``Isaac-Repose-Cube-Allegro-Direct-v0`` environment

Changed
^^^^^^^

* Renamed ``Isaac-Shadow-Hand-Direct-v0`` environments to ``Isaac-Repose-Cube-Shadow-Direct-v0``.
* Renamed ``Isaac-Shadow-Hand-OpenAI-FF-Direct-v0`` environments to ``Isaac-Repose-Cube-Shadow-OpenAI-FF-Direct-v0``.
* Renamed ``Isaac-Shadow-Hand-OpenAI-LSTM-Direct-v0`` environments to ``Isaac-Repose-Cube-Shadow-OpenAI-LSTM-Direct-v0``.


0.8.1 (2024-08-02)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Renamed the folder names for Unitree robots in the manager-based locomotion tasks. Earlier, there was an inconsistency
  in the folder names as some had ``unitree_`` prefix and some didn't. Now, none of the folders have the prefix.


0.8.0 (2024-07-26)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Renamed the action term names inside the manager-based lift-manipulation task. Earlier, they were called
  ``body_joint_pos`` and ``gripper_joint_pos``. Now, they are called ``arm_action`` and ``gripper_action``.


0.7.10 (2024-07-02)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Extended skrl wrapper to support training/evaluation using JAX.


0.7.9 (2024-07-01)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the action space check in the Stable-Baselines3 wrapper. Earlier, the wrapper checked
  the action space via :meth:`gymnasium.spaces.Box.is_bounded` method, which returned a bool
  value instead of a string.


0.7.8 (2024-06-26)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated the skrl RL library integration to the latest release (>= 1.2.0)


0.7.7 (2024-06-14)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated the tasks to use the renamed attribute :attr:`isaaclab.sim.SimulationCfg.render_interval`.


0.7.6 (2024-06-13)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added option to save images for Cartpole Camera environment.


0.7.5 (2024-05-31)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added exporting of empirical normalization layer to ONNX and JIT when exporting the model using
  :meth:`isaaclab.actuators.ActuatorNetMLP.export` method. Previously, the normalization layer
  was not exported to the ONNX and JIT models. This caused the exported model to not work properly
  when used for inference.


0.7.5 (2024-05-28)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a new environment ``Isaac-Navigation-Flat-Anymal-C-v0`` to navigate towards a target position on flat terrain.


0.7.4 (2024-05-21)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Made default device for RSL RL and SB3 configs to "cuda:0".

0.7.3 (2024-05-21)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Introduced ``--max_iterations`` argument to training scripts for specifying number of training iterations.

0.7.2 (2024-05-13)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added Shadow Hand environments: ``Isaac-Shadow-Hand-Direct-v0``, ``Isaac-Shadow-Hand-OpenAI-FF-Direct-v0``,
  and ``Isaac-Shadow-Hand-OpenAI-LSTM-Direct-v0``.


0.7.1 (2024-05-09)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the skrl agent configurations for the config and direct workflow tasks


0.7.0 (2024-05-07)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Renamed all references of ``BaseEnv``, ``RLTaskEnv``, and ``OIGEEnv`` to
  :class:`isaaclab.envs.ManagerBasedEnv`, :class:`isaaclab.envs.ManagerBasedRLEnv`,
  and :class:`isaaclab.envs.DirectRLEnv` respectively.
* Split environments into ``manager_based`` and ``direct`` folders.

Added
^^^^^

* Added direct workflow environments:
  * ``Isaac-Cartpole-Direct-v0``, ``Isaac-Cartpole-Camera-Direct-v0``, ``Isaac-Ant-Direct-v0``, ``Isaac-Humanoid-Direct-v0``.
  * ``Isaac-Velocity-Flat-Anymal-C-Direct-v0``, ``Isaac-Velocity-Rough-Anymal-C-Direct-v0``, ``Isaac-Quadcopter-Direct-v0``.


0.6.1 (2024-04-16)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a new environment ``Isaac-Repose-Cube-Allegro-v0`` and ``Isaac-Repose-Allegro-Cube-NoVelObs-v0``
  for the Allegro hand to reorient a cube. It is based on the IsaacGymEnvs Allegro hand environment.


0.6.0 (2024-03-10)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a new environment ``Isaac-Open-Drawer-Franka-v0`` for the Franka arm to open a drawer. It is
  based on the IsaacGymEnvs cabinet environment.

Fixed
^^^^^

* Fixed logging of extra information for RL-Games wrapper. It expected the extra information to be under the
  key ``"episode"``, but Isaac Lab used the key ``"log"``. The wrapper now remaps the key to ``"episode"``.


0.5.7 (2024-02-28)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Updated the RL wrapper for the skrl library to the latest release (>= 1.1.0)


0.5.6 (2024-02-21)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the configuration parsing to support a pre-initialized configuration object.


0.5.5 (2024-02-05)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Pinned :mod:`torch` version to 2.0.1 in the setup.py to keep parity version of :mod:`torch` supplied by
  Isaac 2023.1.1, and prevent version incompatibility between :mod:`torch` ==2.2 and
  :mod:`typing-extensions` ==3.7.4.3


0.5.4 (2024-02-06)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a check for the flag :attr:`isaaclab.envs.ManagerBasedRLEnvCfg.is_finite_horizon`
  in the RSL-RL and RL-Games wrappers to handle the finite horizon tasks properly. Earlier,
  the wrappers were always assuming the tasks to be infinite horizon tasks and returning a
  time-out signals when the episode length was reached.


0.5.3 (2023-11-16)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Added raising of error in the :meth:`isaaclab_tasks.utils.importer.import_all` method to make sure
  all the packages are imported properly. Previously, error was being caught and ignored.


0.5.2 (2023-11-08)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the RL wrappers for Stable-Baselines3 and RL-Games. It now works with their most recent versions.
* Fixed the :meth:`get_checkpoint_path` to allow any in-between sub-folders between the run directory and the
  checkpoint directory.


0.5.1 (2023-11-04)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the wrappers to different learning frameworks to use the new :class:`isaaclab_tasks.ManagerBasedRLEnv` class.
  The :class:`ManagerBasedRLEnv` class inherits from the :class:`gymnasium.Env` class (Gym 0.29.0).
* Fixed the registration of tasks in the Gym registry based on Gym 0.29.0 API.

Changed
^^^^^^^

* Removed the inheritance of all the RL-framework specific wrappers from the :class:`gymnasium.Wrapper` class.
  This is because the wrappers don't comply with the new Gym 0.29.0 API. The wrappers are now only inherit
  from their respective RL-framework specific base classes.


0.5.0 (2023-10-30)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the way agent configs are handled for environments and learning agents. Switched from yaml to configclasses.

Fixed
^^^^^

* Fixed the way package import automation is handled in the :mod:`isaaclab_tasks` module. Earlier it was
  not skipping the blacklisted packages properly.


0.4.3 (2023-09-25)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Added future import of ``annotations`` to have a consistent behavior across Python versions.
* Removed the type-hinting from docstrings to simplify maintenance of the documentation. All type-hints are
  now in the code itself.


0.4.2 (2023-08-29)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Moved the base environment definition to the :class:`isaaclab.envs.RLEnv` class. The :class:`RLEnv`
  contains RL-specific managers such as the reward, termination, randomization and curriculum managers. These
  are all configured using the :class:`isaaclab.envs.RLEnvConfig` class. The :class:`RLEnv` class
  inherits from the :class:`isaaclab.envs.ManagerBasedEnv` and ``gym.Env`` classes.

Fixed
^^^^^

* Adapted the wrappers to use the new :class:`isaaclab.envs.RLEnv` class.


0.4.1 (2023-08-02)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Adapted the base :class:`IsaacEnv` class to use the :class:`SimulationContext` class from the
  :mod:`isaaclab.sim` module. This simplifies setting of simulation parameters.


0.4.0 (2023-07-26)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Removed the resetting of environment indices in the step call of the :class:`IsaacEnv` class.
  This must be handled in the :math:`_step_impl`` function by the inherited classes.
* Adapted the wrapper for RSL-RL library its new API.

Fixed
^^^^^

* Added handling of no checkpoint available error in the :meth:`get_checkpoint_path`.
* Fixed the locomotion environment for rough terrain locomotion training.


0.3.2 (2023-07-22)
~~~~~~~~~~~~~~~~~~

Added
^^^^^^^

* Added a UI to the :class:`IsaacEnv` class to enable/disable rendering of the viewport when not running in
  headless mode.

Fixed
^^^^^

* Fixed the the issue with environment returning transition tuples even when the simulation is paused.
* Fixed the shutdown of the simulation when the environment is closed.


0.3.1 (2023-06-23)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the argument ``headless`` in :class:`IsaacEnv` class to ``render``, in order to cause less confusion
  about rendering and headless-ness, i.e. that you can render while headless.


0.3.0 (2023-04-14)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a new flag ``viewport`` to the :class:`IsaacEnv` class to enable/disable rendering of the viewport.
  If the flag is set to ``True``, the viewport is enabled and the environment is rendered in the background.
* Updated the training scripts in the ``scripts/reinforcement_learning`` directory to use the new flag ``viewport``.
  If the CLI argument ``--video`` is passed, videos are recorded in the ``videos/train`` directory using the
  :class:`gym.wrappers.RecordVideo` wrapper.

Changed
^^^^^^^

* The :class:`IsaacEnv` class supports different rendering mode as referenced in OpenAI Gym's ``render`` method.
  These modes are:

  * ``rgb_array``: Renders the environment in the background and returns the rendered image as a numpy array.
  * ``human``: Renders the environment in the background and displays the rendered image in a window.

* Changed the constructor in the classes inheriting from :class:`IsaacEnv` to pass all the keyword arguments to the
  constructor of :class:`IsaacEnv` class.

Fixed
^^^^^

* Clarified the documentation of ``headless`` flag in the :class:`IsaacEnv` class. It refers to whether or not
  to render at every sim step, not whether to render the viewport or not.
* Fixed the unit tests for running random agent on included environments.

0.2.3 (2023-03-06)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Tuned the observations and rewards for ``Isaac-Lift-Franka-v0`` environment.

0.2.2 (2023-03-04)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the issue with rigid object not working in the ``Isaac-Lift-Franka-v0`` environment.

0.2.1 (2023-03-01)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a flag ``disable_contact_processing`` to the :class:`SimCfg` class to handle
  contact processing effectively when using TensorAPIs for contact reporting.
* Added verbosity flag to :meth:`export_policy_as_onnx` to print model summary.

Fixed
^^^^^

* Clarified the documentation of flags in the :class:`SimCfg` class.
* Added enabling of ``omni.kit.viewport`` and ``isaacsim.replicator`` extensions
  dynamically to maintain order in the startup of extensions.
* Corrected the experiment names in the configuration files for training environments with ``rsl_rl``.

Changed
^^^^^^^

* Changed the default value of ``enable_scene_query_support`` in :class:`SimCfg` class to False.
  The flag is overridden to True inside :class:`IsaacEnv` class when running the simulation in
  non-headless mode.

0.2.0 (2023-01-25)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added environment wrapper and sequential trainer for the skrl RL library
* Added training/evaluation configuration files for the skrl RL library

0.1.2 (2023-01-19)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Added the flag ``replicate_physics`` to the :class:`SimCfg` class.
* Increased the default value of ``gpu_found_lost_pairs_capacity`` in :class:`PhysxCfg` class

0.1.1 (2023-01-18)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed a bug in ``Isaac-Velocity-Anymal-C-v0`` where the domain randomization is
  not applicable if cloning the environments with ``replicate_physics=True``.

0.1.0 (2023-01-17)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Initial release of the extension.
* Includes the following environments:

  * ``Isaac-Cartpole-v0``: A cartpole environment with a continuous action space.
  * ``Isaac-Ant-v0``: A 3D ant environment with a continuous action space.
  * ``Isaac-Humanoid-v0``: A 3D humanoid environment with a continuous action space.
  * ``Isaac-Reach-Franka-v0``: A end-effector pose tracking task for the Franka arm.
  * ``Isaac-Lift-Franka-v0``: A 3D object lift and reposing task for the Franka arm.
  * ``Isaac-Velocity-Anymal-C-v0``: An SE(2) velocity tracking task for legged robot on flat terrain.
