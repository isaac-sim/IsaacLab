Changelog
---------

.. towncrier release notes start

5.0.0 (2026-12-30)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Changed :obj:`~isaaclab_assets.robots.unitree.G1_CFG` and
  :obj:`~isaaclab_assets.robots.unitree.G1_MINIMAL_CFG` to the 29-DOF Unitree G1 without hands and with the BeyondMimic
  motor gains, which has been tested in sim-to-real transfer. It has no fingers and different elbow, wrist and waist
  joints: update joint names and actuator overrides, and retrain policies. Use ``G1_LEGACY_CFG`` and
  ``G1_LEGACY_MINIMAL_CFG`` to retain the original assets, gains and collision settings.

Deprecated
^^^^^^^^^^

* Deprecated ``G1_LEGACY_CFG`` and ``G1_LEGACY_MINIMAL_CFG``, the former ``G1_CFG`` and ``G1_MINIMAL_CFG``. They will be
  removed in 3.2. Migrate to :obj:`~isaaclab_assets.robots.unitree.G1_CFG` and
  :obj:`~isaaclab_assets.robots.unitree.G1_MINIMAL_CFG`.
* Deprecated ``G1_29DOF_CFG``. It will be removed in 3.2. Use :obj:`~isaaclab_assets.robots.unitree.G1_HIGH_PD_CFG`,
  which is the same configuration.


4.0.4 (2026-12-19)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed NaN in ``Isaac-Velocity-Rough-G1`` under MuJoCo Warp by raising the G1 hand joint armature from
  0.001 to 0.02. MuJoCo Warp drops the implicit damping of saturated actuators, which made the light hand
  joints unstable under the arm group's damping.


4.0.3 (2026-12-16)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** :data:`~isaaclab_assets.robots.universal_robots.UR10_LONG_SUCTION_CFG` and
  :data:`~isaaclab_assets.robots.universal_robots.UR10_SHORT_SUCTION_CFG` now compensate gravity on Newton.
  Their ``spawn.rigid_props`` is a list. Apply overrides to the corresponding ``PhysxRigidBodyCfg`` or
  ``MujocoRigidBodyCfg`` entry.


4.0.2 (2026-12-15)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``GALBOT_ONE_CHARLIE_HIGH_PD_CFG`` for left-arm differential IK tracking.
* Added ``GALBOT_ONE_CHARLIE_NEWTON_CFG`` with gravity compensation and finite gains for MuJoCo Warp.


4.0.1 (2026-12-14)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed :data:`~isaaclab_assets.robots.pick_and_place.PICK_AND_PLACE_CFG` to stiffen and damp the height limit
  of its head on Newton.


4.0.0 (2026-12-12)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed the ``ARL_ROBOT_1_CFG`` and ``CRAZYFLIE_CFG`` robot configurations.


3.0.3 (2026-12-11)
~~~~~~~~~~~~~~~~~~

Deprecated
^^^^^^^^^^

* Deprecated ``FRANKA_PANDA_LEGACY_CFG`` and ``FRANKA_PANDA_LEGACY_HIGH_PD_CFG``. They will be removed in 3.2.
  Migrate to ``FRANKA_PANDA_CFG`` and ``FRANKA_PANDA_HIGH_PD_CFG`` respectively.
  Select the flat asset's physics and collider variants, update arm actuator overrides to
  ``panda_arm``, and revalidate controllers and saved policies with the new asset.

Removed
^^^^^^^

* **Breaking:** Removed ``ALLEGRO_HAND_FRICTION_REPLACEMENTS``, ``KUKA_ALLEGRO_FRICTION_REPLACEMENTS`` and
  ``SHADOW_HAND_FRICTION_REPLACEMENTS``. The robots' actuator configurations declare these friction efforts, which
  articulations write on every physics backend.

Fixed
^^^^^

* Fixed the hip roll joint effort and velocity limits in ``G1_29DOF_CFG`` and ``G129_CFG_WITH_DEX3_BASE_FIX``
  to 139 Nm and 20 rad/s to match the Unitree G1 rev 1.0 URDF. ``G1_INSPIRE_FTP_CFG`` clones ``G1_29DOF_CFG``
  and inherits the same new limits.


3.0.2 (2026-12-09)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated the Asimov 1 USD path for the Isaac Sim 6.3 asset release.


3.0.1 (2026-12-08)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed :data:`~isaaclab_assets.robots.anymal.ANYDRIVE_3_LSTM_ACTUATOR_CFG` and
  :data:`~isaaclab_assets.robots.unitree.GO1_ACTUATOR_CFG` to ONNX network files, which Newton runs inside its CUDA graph.
* Changed the asset configurations to import PhysX schema configurations from :mod:`isaaclab_ov.sim.schemas`.
  The package now depends on ``isaaclab_ov`` instead of ``isaaclab_isaacsim``.


3.0.0 (2026-12-03)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added recorded Isaac Sim PhysX joint and body orders for OpenArm and Digit assets to preserve legacy checkpoint axes when migrating task defaults to OvPhysX.
* Added ``H2_SHARPA_CFG``, the Unitree H2 humanoid with Sharpa Wave hands, to
  ``isaaclab_assets.robots.unitree``. It backs the two RLinf GR00T post-training tasks.

Changed
^^^^^^^

* **Breaking:** Changed :obj:`~isaaclab_assets.robots.franka.FRANKA_ROBOTIQ_GRIPPER_CFG` to spawn a corrected Franka
  asset and select its ``Robotiq_2F_85`` gripper variant, because the arm links of the Isaac Sim asset carry
  placeholder inertias (centers of mass at the link origins, inertias near zero). The asset is hosted under
  ``IsaacLab/Robots/FrankaEmika/Robotiq/franka_robotiq_2F_85.usd`` on the Isaac Lab Nucleus. The arm
  links take the inertial properties of the Isaac Lab Franka asset, the Franka hand body ``panda_hand`` is replaced by
  the flange body ``panda_link8`` that carries the gripper, the finger pads have convex-decomposition colliders with a
  friction material, and the arm effort limits are the Franka torque limits (87 and 12 N·m instead of 5200 and
  720 N·m). Rename ``panda_hand`` to ``panda_link8`` in body selectors and requalify policies trained with the
  previous configuration.

Fixed
^^^^^

* Fixed :obj:`~isaaclab_assets.robots.franka.FRANKA_ROBOTIQ_GRIPPER_CFG` sagging under gravity on Newton, which reads
  the disabled gravity of rigid bodies only on the physics scene: MuJoCo Warp now compensates gravity on the bodies,
  matching the weightless arm on PhysX.


2.3.0 (2026-11-17)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``H2_CFG`` for the official Unitree H2 USD asset with 31 actuated joints, locomotion PD gains,
  and an initial height that places the soles close to the ground.
* Used the published Isaac Lab H2 USD asset.

Fixed
^^^^^

* Removed the zero solver velocity limit from the G129 Dex3 waist actuators, which caused unstable arm motion.


2.2.0 (2026-11-14)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :obj:`~isaaclab_assets.robots.asimov_1.ASIMOV_1_CFG` for the Asimov-1 humanoid with delayed PD actuators.


2.1.0 (2026-10-17)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added MicroDuck backlash configurations for the walking and all-collisions variants, with
  fourteen passive gearbox-play hinges per robot.
* Added configurations for the Pollen Robotics MicroDuck walking and all-collisions variants with
  BAM servos, and :data:`~isaaclab_assets.robots.microduck.MICRODUCK_JOINT_NAMES` with its leg and
  head subsets in the robot's servo order. The configurations require native Newton actuator
  execution with the MJWarp solver.
* Added robot-owned OVPhysX friction migration profiles derived from Allegro, Kuka-Allegro, and Shadow Hand actuator settings.


2.0.1 (2026-10-03)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the Disney Research legs and four-bar pole configurations to load their USD over HTTPS when spawned,
  instead of cloning the Newton asset repository on import.


2.0.0 (2026-10-02)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``FRANKA_MINIMAL_CFG`` using the same USD and actuator settings as ``FRANKA_PANDA_CFG`` with only
  hand and fingertip colliders for applications that do not need arm contacts.

Changed
^^^^^^^

* **Breaking:** Enabled full primitive arm and gripper collisions in ``FRANKA_PANDA_CFG`` and its high-PD
  derivative. Use ``FRANKA_MINIMAL_CFG`` or select ``Colliders=gripper_only`` to retain the previous reduced
  collision scope. Requalify policies against the chosen robot configuration.
* **Breaking:** changed ``FRANKA_PANDA_CFG`` and ``FRANKA_PANDA_HIGH_PD_CFG`` to use the shared
  flat Franka asset with gripper-only collisions, a single ``panda_arm`` actuator group,
  and a driven leader finger with a passive mimic follower.
  Use ``FRANKA_PANDA_LEGACY_CFG`` and ``FRANKA_PANDA_LEGACY_HIGH_PD_CFG`` to retain the
  original USD path, shoulder/forearm actuator groups, gains, and collision settings.
  Select the ``Physics`` variant for the backend when using the main configs.
* **Breaking:** the published ``franka_panda.usda`` now contains the flat asset. Consumers
  needing the former nested hierarchy can explicitly select ``franka_panda_nestedInstance.usda``.


1.0.0 (2026-09-20)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Changed the shipped robot configurations to the composable physics-schema
  fragment API. The ``rigid_props``, ``collision_props``, ``articulation_props`` and
  ``joint_drive_props`` spawner fields now hold a fragment (or a list for multiple fragments) instead of a legacy
  properties config, and the non-USD ``fix_root_link`` and ``ensure_drives_exist`` knobs are set
  on the spawner itself. The authored USD attributes are unchanged, but code that tuned a shipped
  configuration in place must be updated:

  * Single-fragment slots retain direct field access, for example
    ``FRANKA_PANDA_HIGH_PD_CFG.spawn.rigid_props.disable_gravity = True``.
    When a slot holds multiple fragments, select the one carrying the field, e.g.
    ``next(f for f in cfg.spawn.articulation_props if isinstance(f, PhysxArticulationCfg))`` for
    the PhysX solver iteration counts.
  * Set ``fix_root_link`` and ``ensure_drives_exist`` on the spawner, for example
    ``G1_INSPIRE_FTP_CFG.spawn.fix_root_link = True`` instead of
    ``G1_INSPIRE_FTP_CFG.spawn.articulation_props.fix_root_link = True``.

* Changed articulation self-collision to be authored for both backends, by
  :class:`~isaaclab_physx.sim.schemas.PhysxArticulationCfg` and
  :class:`~isaaclab_newton.sim.schemas.NewtonArticulationCfg`, matching what the legacy writer
  mirrored automatically.


0.8.2 (2026-09-17)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed :obj:`~isaaclab_assets.robots.agility.DIGIT_V4_CFG` to disable colliders on the
  RealSense camera mount's decoration meshes and to split actuators into a stable-armature and a
  low-armature group, matching what the Digit velocity tasks previously configured per-task.


0.8.1 (2026-09-11)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed :attr:`SHADOW_HAND_PHYSX_CFG` and :attr:`SHADOW_HAND_NEWTON_CFG` to select the
  Shadow Hand asset's ``Colliders="simplified"`` variant. Set ``spawn.variants["Colliders"]``
  to ``"full"`` to use the previous collision model.


0.8.0 (2026-09-06)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``JOINT_NAMES``, ``TENDON_NAMES``,
  ``TENDON_POSITION_LIMITS`` and ``FINGERTIP_NAMES`` to
  :mod:`~isaaclab_assets.robots.shadow_hand`, so a task can name the hand's sixteen joint-driving
  motors, its four tendon-driving motors and their commandable range without restating them.
  ``SHADOW_HAND_PHYSX_CFG`` and ``SHADOW_HAND_NEWTON_CFG`` select the PhysX and Newton variants.

Changed
^^^^^^^

* Changed the Shadow Hand configurations to spawn one asset and select the physics engine through
  its ``Physics`` USD variant, replacing the two separate PhysX and Newton assets whose joints were
  named differently. Both engines now spawn the hand at the same orientation; the previous assets
  needed two, because one baked a root orientation that the other did not.

* Changed ``SHADOW_HAND_CFG`` to spawn the asset with its default ``Physics`` variant. Use
  ``SHADOW_HAND_PHYSX_CFG`` or ``SHADOW_HAND_NEWTON_CFG`` to select an engine explicitly.

Removed
^^^^^^^

* Removed ``SHADOW_ACTUATED_JOINT_NAMES``; use ``JOINT_NAMES`` for the sixteen joint-driving
  motors and ``TENDON_NAMES`` for the four tendon-driving ones. The removed list named all twenty
  motors, so code that fed it to ``find_joints`` was asking for four joints that do not exist.

* Removed ``SHADOW_FINGERTIP_BODY_NAMES``; use ``FINGERTIP_NAMES``.

Fixed
^^^^^

* Fixed the Shadow Hand asset applying an articulation-root schema to two prims, which made any
  consumer that resolves the root by search fail with ``Expected 1 prims ... found 2`` once the
  asset was loaded in Kit. ``JointWrenchSensor`` hit this on every backend, so the manager-based
  reorientation environment could not start. The second schema carried one attribute, the Newton
  self-collision flag, which the configuration already supplies for both engines; removing both
  leaves a single articulation root.

* Removed configuration that restated the asset or its defaults: the joint drive type, which the
  asset authors on every joint, and ``soft_joint_pos_limit_factor`` and
  ``activate_contact_sensors``, which repeated their defaults. What remains differs between the two
  variants only in the selected USD variant and the PhysX solver settings, which Newton ignores.


0.7.0 (2026-09-05)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the Unitree Go1 and Go2 leg actuator limits ignoring the knee reduction. Both robots applied
  the hip and thigh limits to the calf joints, which capped calf torque well below its rated value and
  let the torque-speed curve keep motoring past its rated speed. The calf joints now use the limits
  authored in ``go1.usd`` and ``go2.usd`` (Go1: 35.55 N·m, 20.06 rad/s; Go2: 45.43 N·m, 15.70 rad/s),
  and the hip and thigh limits were aligned with the same assets (23.7 N·m, 30.1 rad/s).

  These robots now produce more calf torque at lower calf speeds, so policies trained on the previous
  configuration should be retrained rather than reused directly.


0.6.6 (2026-09-03)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Updated ``SO101_CFG`` to use the SysID-capable asset and resolve actuator gains, friction, armature,
  and limits from its default Newton MJWarp USD variant. The USD-authored actuator group is now named ``usd``. The
  config also uses the workshop operational joint pose, inherits root fixation from the USD, disables
  self-collisions, enables contact sensors, and applies a 0.98 soft joint-limit factor. Tasks that require the
  previous simulation gains should migrate to ``SO101_HIGH_PD_CFG``, which retains the prior high-PD actuator
  behavior.

Fixed
^^^^^

* Fixed ``SO101_CFG`` running convex decomposition instead of using the asset's authored convex hulls.


0.6.5 (2026-08-21)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed self-collisions being uncontrolled under Newton for
  :data:`~isaaclab_assets.robots.allegro.ALLEGRO_HAND_CFG`,
  :data:`~isaaclab_assets.robots.shadow_hand.SHADOW_HAND_CFG`,
  :data:`~isaaclab_assets.robots.shadow_hand.SHADOW_HAND_NEWTON_CFG`, and
  :data:`~isaaclab_assets.robots.kuka_allegro.KUKA_ALLEGRO_CFG`. Their ``articulation_props`` used
  the deprecated PhysX-only ``ArticulationRootPropertiesCfg``, which never authored the
  ``newton:selfCollisionEnabled`` attribute Newton's schema resolver checks. They now pass a
  ``PhysxArticulationCfg`` + ``NewtonArticulationCfg`` fragment pair so ``enabled_self_collisions``
  is authored on both backends explicitly.


0.6.4 (2026-08-14)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed prim path expressions to spell a single path segment ``[^/]`` rather than ``.``, so each
  pattern selects what it selected before now that ``.`` matches ``/`` in
  :func:`~isaaclab.sim.utils.find_matching_prims`.


0.6.3 (2026-08-05)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Updated the Menagerie Franka configuration to use its corrected USD-authored arm drive gains.


0.6.2 (2026-08-01)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the DR Legs feet colliding as bounding boxes by setting an explicit ``convexHull`` mesh
  approximation on :data:`~isaaclab_assets.robots.dr_legs.DR_LEGS_IMPLICIT_PD_CFG`.


0.6.1 (2026-07-30)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :data:`~isaaclab_assets.sensors.GELSIGHT_MINI_CFG` to use the available GelSight render data.


0.6.0 (2026-07-29)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab_assets.robots.franka.FRANKA_PANDA_MENAGERIE_CFG` for the
  MuJoCo Menagerie-derived Franka asset with cross-backend actuator overrides.
* Added ``SHADOW_HAND_NEWTON_CFG``, the Newton (MJWarp) Shadow Hand configuration,
  shared by the reorientation and handover tasks.


0.5.0 (2026-07-24)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the dexterous-hand actuated-joint and fingertip body-name lists
  (:obj:`~isaaclab_assets.robots.shadow_hand.SHADOW_ACTUATED_JOINT_NAMES`,
  :obj:`~isaaclab_assets.robots.shadow_hand.SHADOW_FINGERTIP_BODY_NAMES`,
  :obj:`~isaaclab_assets.robots.allegro.ALLEGRO_ACTUATED_JOINT_NAMES`,
  :obj:`~isaaclab_assets.robots.allegro.ALLEGRO_FINGERTIP_BODY_NAMES`) to the
  robot asset modules so tasks can reference them from a single source.

Changed
^^^^^^^

* **Breaking:** Removed ``ISAACLAB_ASSETS_METADATA`` from :mod:`isaaclab_assets`.
  This constant was populated from the now-deleted ``config/extension.toml`` Kit extension manifest.
* Updated ``FRANKA_PANDA_CFG`` USD path to the new Nucleus location under
  ``Robots/FrankaEmika/Legacy/panda_instanceable.usd``.
* Changed :obj:`~isaaclab_assets.robots.franka.FRANKA_PANDA_CFG` to load the Franka Panda
  from its new ``Robots/FrankaEmika/Legacy/panda_instanceable.usd`` location, following the
  asset reorganization on the Nucleus server. The robot model itself is unchanged.
* Changed the :obj:`~isaaclab_assets.robots.kuka_allegro.KUKA_ALLEGRO_CFG` actuator
  parameters to identified values: per-joint effort limits, stiffness, damping, and armature
  derived from the iiwa7 and Allegro hand references (Drake models, Wonik Robotics
  datasheet), motor velocity limits for MDP checks, and gravity enabled on the rigid bodies.

Removed
^^^^^^^

* Removed ``config/extension.toml`` Kit extension manifest. Inter-package dependencies are now
  declared via PEP 508 ``file:`` references in ``[project.dependencies]`` of ``pyproject.toml``.

Fixed
^^^^^

* Fixed excessive simulation joint velocity limits in the DR Legs asset.


0.4.2 (2026-07-07)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :data:`~isaaclab_assets.robots.fourbar_pole.FOURBAR_POLE_CFG` for a parallel
  four-bar linkage with an inverted pendulum pole on the coupler.


0.4.1 (2026-07-04)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :data:`~isaaclab_assets.robots.dr_legs.DR_LEGS_IMPLICIT_PD_CFG` for the Disney DR Legs
  closed-loop biped.


0.4.0 (2026-06-27)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :obj:`~isaaclab_assets.robots.so101.SO101_CFG` and
  :obj:`~isaaclab_assets.robots.so101.SO101_HIGH_PD_CFG` configurations for the
  TheRobotStudio SO-101 5-DOF follower arm.


0.3.4 (2026-05-12)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_assets.robots.unitree.G129_CFG_WITH_DEX3_BASE_FIX` robot configuration
  for the Unitree G1 29-DOF with Dex3 hands.


0.3.3 (2026-04-29)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added configuration for Flexiv Rizon 4s with Grav parallel gripper for manipulation tasks.


0.3.2 (2026-04-13)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed Cassie failing to load on Newton by enabling
  :attr:`~isaaclab.sim.schemas.JointDrivePropertiesCfg.ensure_drives_exist`
  in :data:`~isaaclab_assets.robots.cassie.CASSIE_CFG`.


0.3.1 (2026-02-17)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Configuration for Flexiv Rizon 4s robot used for manipulation tasks.

0.3.0 (2026-01-30)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the quaternion ordering to match warp, PhysX, and Newton native XYZW quaternion ordering.

0.2.4 (2025-11-26)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Configuration for OpenArm robots used for manipulation tasks.

0.2.3 (2025-08-11)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Configuration for G1 robot used for locomanipulation tasks.

0.2.2 (2025-03-10)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added configuration for the Fourier GR1T2 robot.

0.2.1 (2025-01-14)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added configuration for the Humanoid-28 robot.


0.2.0 (2024-12-27)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Restructured the assets directory into ``robots`` and ``sensors`` subdirectories.


0.1.4 (2024-08-21)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added configuration for the Inverted Double Pendulum on a Cart robot.


0.1.2 (2024-04-03)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added configurations for different arms from Kinova Robotics and Rethink Robotics.


0.1.1 (2024-03-11)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added configurations for allegro and shadow hand assets.


0.1.0 (2023-12-20)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Moved all assets' configuration from ``isaaclab`` to ``isaaclab_assets`` extension.
