Changelog
---------

.. towncrier release notes start

2.0.3 (2026-12-31)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed inconsistent roll and yaw observations at gimbal lock in the Warp Ant and Humanoid locomotion tasks.
* Fixed MDP2 Lift sampling geometry from the current stage when the asset belonged to a different simulation.


2.0.2 (2026-12-23)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the ``IsaacBenchmark-Aloha-Clutter`` MDP2 environment, a contact-rich tabletop scene with camera observations for
  benchmarking physics and rendering throughput.


2.0.1 (2026-12-22)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Converted MDP2 environments to named task config groups. Use attribute access such as
  ``cfg.task.rewards.alive`` or call ``cfg.task.to_task_cfg()`` for the dictionary representation.
* Simplified MDP2 joint resets with ``mdp.reset_joints`` and defined single-use task defaults directly on environments.


2.0.0 (2026-12-19)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Changed the contact sensors of the MDP2 velocity tasks (ANYmal-B/C/D, A1, Cassie, G1 and H1) to sense
  only the robot bodies with colliders, through the new ``contact_forces_on`` helper. The other bodies never reported a
  contact. Code that indexes these sensors' buffers by position must look the bodies up by name.
* **Breaking:** Removed ANYmal-D's ``undesired_contacts`` reward, and with it its log entry: its minimal colliders leave
  the thighs without colliders, so the reward was always zero.
* Changed the ``newton_kamino`` presets of ``Isaac-Cartpole-MDP2`` and ``Isaac-Cartpole-Camera-MDP2`` from LLTB to
  LLTBRCM, the new Kamino SCC default.
* Changed ``Isaac-Velocity-Flat-MicroDuck-MDP2`` to use the shared MDP2 root velocity, gravity, yaw tracking,
  joint limit and orientation terms instead of local copies.
* Changed the ``Isaac-Lift-Franka-MDP2``, ``Isaac-Lift-KukaAllegro-MDP2``, ``Isaac-Reach-Franka-MDP2`` and
  ``Isaac-Reach-UR10-MDP2`` registrations to name themselves in ``pretrained_checkpoint_task``, so they keep their own
  published checkpoints: those of the tasks they migrate do not fit their observations or robot settings.


1.5.0 (2026-12-18)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the ``Isaac-Velocity-Flat-MicroDuck-MDP2`` task and RSL-RL preset to MDP2 with Newton MJWarp and OVPhysX.


1.4.1 (2026-12-16)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed ``Isaac-Cartpole-Camera-MDP2`` to render the scene's distant light at the camera's default exposure, now
  that Newton cameras apply it, instead of a dimmed light with neutral exposure.


1.4.0 (2026-12-15)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``Isaac-Stack-Cube-Franka-MDP2``, the Franka stacking three cubes, trained with PPO from a sparse reward and
  start states that the task's own generators sample for each stage of the stack, drawn by their recent success.
* Added ``Isaac-Stack-Cube-Franka-Camera-MDP2``, the Franka stack with a CNN policy on fixed and wrist RGB images and a
  critic on the full state, and an RSL-RL distillation agent that learns from a trained state policy.


1.3.0 (2026-12-12)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``IsaacContrib-Velocity-Trail-AnymalD-MDP2``, velocity tracking with ANYmal D along the trail terrains of
  :mod:`isaaclab_contrib.terrains`.
* Added ``ovphysx`` physics presets to the MDP2 Lift and velocity tasks, with the values of their core counterparts.
* Added MDP1's logs to the MDP2 tasks: ``Metrics/success_rate`` for each task, the velocity errors of the velocity
  tasks, the pose errors of the Reach and Lift tasks, and the curricula of Reach and Lift under ``Curriculum/``.
* Added camera images to ``Isaac-Cartpole-Camera-MDP2``, which the RSL-RL runner logs.
* Added ``Isaac-Lift-SO101-MDP2``, the SO-101 arm lifting a 3 cm cube, with Newton MJWarp and OvPhysX presets.

Changed
^^^^^^^

* **Breaking:** Replaced the Lift task's ``adr_progress`` quantity with ``adr_fraction``, logged as ``Curriculum/adr``.
* **Breaking:** Moved ``survival`` from the locomotion tasks' ``mdp`` to :data:`isaaclab_experimental.mdp2.mdp.survival`.
* **Breaking:** Replaced the Reach task's ``action_rate_scale`` and ``joint_vel_scale`` quantities with
  ``action_rate_weight`` and ``joint_vel_weight``, the weights of their penalties, logged as MDP1's
  ``Curriculum/action_rate`` and ``Curriculum/joint_vel``. The penalties have a weight of 1.0 and these as scales.
* **Breaking:** Changed ``Isaac-Lift-Franka-MDP2`` to lift one cube, observed through its pose, from a reset bank
  without clearance checks, and to train for 2000 iterations. The heterogeneous objects, their point clouds and the
  clearance checks of the reset bank are now ``Isaac-Lift-KukaAllegro-MDP2``'s own.
* **Breaking:** Moved the lift tasks' start-state terms and clearance criteria to their ``reset`` module, and the point
  cloud sampling to their ``mdp`` module. ``object_quat_b`` is now ``object_pose_b``, the object's position and
  orientation, and ``object_ee_distance`` takes an ``offset`` in the bodies' frames and a ``no_contact_scale``.


1.2.1 (2026-12-11)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Switched the MDP2 Cartpole and Cartpole Camera ``newton_kamino`` presets to split constraint coupling (SCC).
  Revalidate policies trained with P-ADMM; use the original Isaac Lab and Newton revisions for exact reproduction.
* Removed the ignored ``collision_group`` settings from task scenes.


1.2.0 (2026-12-09)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``Isaac-Cartpole-Camera-MDP2``, which balances the pole from the last two RGB frames of a camera.
* Added ``Isaac-Lift-Franka-MDP2``, MDP1's ``Isaac-Lift-Franka`` written with :mod:`isaaclab_experimental.mdp2`: its
  reset states start most episodes in an aligned pre-grasp of the gripper, through the lift terms
  ``reset_to_grasp`` and ``reset_joints_shared_offset``, and its motion penalties grow with the curriculum through
  :attr:`~isaaclab_experimental.mdp2.Reward.scale`. The lift tasks share ``LIFT_TASK`` and
  ``RESET_STATE_GENERATOR`` of ``mdp2.lift.lift_env_cfg``, as the manager lift tasks share their base config.
* Added the ``Isaac-Reach-SO101-MDP2`` task.
* Added ``ovphysx`` physics presets to the MDP2 Cartpole, Reach, and locomotion tasks, with the values of their core
  counterparts, and the renderer presets of core, ``ovrtx`` among them, to ``Isaac-Cartpole-Camera-MDP2``. The Lift and
  velocity tasks still run on Newton only, as their material and gravity events write Newton's model.
* Added an RSL-RL configuration of ``Isaac-Cartpole-Camera-MDP2`` to the MDP2 package, with 32-step rollouts, in place
  of the core one. The task films the cart-pole on a black background with neutral exposure, and OVRTX renders it in
  RTX Minimal mode with full MDL shading.

Changed
^^^^^^^

* Moved the MDP2 tasks of :mod:`isaaclab_tasks_experimental.mdp2` to the layout of
  ``isaaclab_tasks.core``, so they can replace it: ``lift_kuka_allegro`` became ``lift`` with
  ``config/kuka_allegro``, ``velocity_flat`` and ``velocity_<robot>`` became ``velocity`` with
  ``config/<robot>``, and the Reach and locomotion robots moved to ``reach/config/<robot>`` and
  ``locomotion/<robot>``. Task IDs are unchanged; update imports of the moved modules.
* Changed the MDP2 Unitree Go2 flat velocity task to build on the shared ``velocity_env_cfg`` task, as the core
  velocity tasks do, instead of the shared task building on Go2's.
* Renamed the MDP2 environment configurations to drop their ``MDP2`` suffix, such as ``AntMDP2EnvCfg`` to
  ``AntEnvCfg``.
* Changed the MDP2 Reach, Lift, and locomotion base tasks to leave the uses that each robot sets ``MISSING`` instead
  of ``None``, and the Lift clearance terms to take the poses they read as inputs.
* Changed the MDP2 Reach tasks to define their scene, physics, and RSL-RL agent configurations instead of importing
  them from MDP1's Reach tasks.
* Changed the MDP2 Reach tasks to disable the robots' collisions and shrink MJWarp's constraint buffers, and the
  Franka to the gripper-only colliders of :data:`~isaaclab_assets.FRANKA_MINIMAL_CFG`.
* Changed the MDP2 Reach RSL-RL agents to train in 300 iterations of four learning epochs, which converge in under
  a minute.
* Changed the MDP2 Reach tasks to raise their motion penalties with a ``step_threshold`` curriculum that scales the
  rewards, in each world at its first reset after 4500 steps, instead of overwriting the reward weights of every world.
* Changed the MDP2 Franka lift to define its robot configuration instead of importing it from MDP1's Lift task.
* Changed the ``abnormal_robot`` term of the MDP2 lift tasks to take ``joint_vel_limits``, the soft or the solver's
  limits, instead of ``soft_joint_vel_limits``, and a ``factor`` on them.
* Changed the MDP2 locomotion and velocity tasks to define their scene, physics, and RSL-RL agent configurations
  instead of importing them from MDP1's tasks. The velocity tasks share one flat scene, without MDP1's ground
  texture and sky.
* Changed the MDP2 Ant and Humanoid tasks to train for 400 and 600 iterations, which reach over 95% of the reward
  of 1000 iterations, on Newton and OvPhysX.
* Changed the MDP2 tasks to play with 16 environments.

Removed
^^^^^^^

* Removed ``Isaac-Cartpole-Direct-MDP2``. MDP2 has no direct and manager workflows; use
  ``Isaac-Cartpole-MDP2``.
* Removed ``ReachRLEnv`` and the ``curriculum_after_steps``, ``curriculum_action_rate``, and ``curriculum_joint_vel``
  fields of the MDP2 ``ReachEnvCfg``: the ``reward_schedule`` event and the ``action_rate_scale`` and
  ``joint_vel_scale`` quantities of the Reach task replace them.

Fixed
^^^^^

* Fixed the MDP2 UR10 Reach diverging on MJWarp by giving its arm joints armature.


1.1.1 (2026-12-08)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the task configurations to import PhysX schema configurations from :mod:`isaaclab_ov.sim.schemas`.


1.1.0 (2026-12-03)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Registered the experimental MDP2 tasks ``Isaac-Cartpole-Direct-MDP2``, ``Isaac-Reach-UR10-MDP2``,
  ``Isaac-Reach-Franka-MDP2``, ``IsaacContrib-Velocity-Flat-UnitreeA1-MDP2``, ``Isaac-Velocity-Flat-Cassie-MDP2``,
  ``Isaac-Velocity-Flat-G1-MDP2``, ``Isaac-Velocity-Flat-H1-MDP2``, ``Isaac-Velocity-Flat-AnymalD-MDP2``,
  ``IsaacContrib-Velocity-Flat-AnymalB-MDP2``, ``IsaacContrib-Velocity-Flat-AnymalC-MDP2``,
  ``IsaacContrib-Velocity-Flat-UnitreeGo1-MDP2``, ``Isaac-Ant-MDP2`` and ``Isaac-Humanoid-MDP2``.

Changed
^^^^^^^

* Updated the experimental Kuka Allegro task to use Newton's synchronization on every solver step.
* Moved the MDP2 tasks of ``isaaclab_tasks.mdp2`` into :mod:`isaaclab_tasks_experimental.mdp2`, with their IDs
  unchanged.
* Moved the Warp tasks that ``--frontend warp`` runs from ``isaaclab_tasks_experimental.core`` to
  ``isaaclab_tasks_experimental.deprecated.core``. MDP2 replaces them.
* Changed ``Isaac-Velocity-Flat-WalkStand-UnitreeGo2-MDP2`` to give its walking and standing tasks their worlds with
  :func:`~isaaclab_experimental.mdp2.split`.
* Changed ``Isaac-Lift-KukaAllegro-MDP2`` to record its success and curriculum progress with ``Quantity(record=True)``.
* Changed the locomotion and Reach MDP2 tasks to record their metrics with ``Quantity(record=True)``.
* Changed ``Isaac-Lift-KukaAllegro-MDP2`` to reset through ``isaaclab_experimental.mdp2.mdp.reset_to_states`` with the
  MDP1 lift sampler settings and, as MDP1, 1024 reset states per object shared by the worlds that spawned it,
  replacing its task-local reset state bank.

Removed
^^^^^^^

* **Breaking:** Removed the task-local ``reset_bank.py`` of ``Isaac-Lift-KukaAllegro-MDP2``, its ``reset_from_bank``
  term, and its ``bank_size``, ``history_length``, ``target_success_rate`` and ``kappa`` parameters. Use
  :func:`~isaaclab_experimental.mdp2.mdp.reset_to_states` with ``source=FromTask(..., num_states=...)`` and a
  :class:`~isaaclab.envs.reset.ResetStateSamplerCfg` with a
  :class:`~isaaclab.envs.reset.BetaSamplingScoreCfg`, and read the reset states with
  :func:`~isaaclab_experimental.mdp2.mdp.get_reset_states`.


1.0.2 (2026-10-27)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Reused shared Warp quaternion and rigid-body mathematics in task terms and reorientation.

Fixed
^^^^^

* Corrected reorientation angular error to use xyzw components and shared shortest-rotation math.


1.0.1 (2026-10-10)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the Warp twin of :func:`~isaaclab_tasks.core.velocity.mdp.feet_slide` reading the articulation body velocities
  with the contact sensor's body indices and ignoring the body selection of ``asset_cfg``. It now indexes each with its
  own selection, so the reward is correct when the sensor and the articulation index the selected bodies
  differently, for example under ``body_ordering`` or with a sensor that tracks only the feet.


1.0.0 (2026-10-01)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added Warp MDP twins for :func:`~isaaclab_tasks.core.locomotion.mdp.terminated_penalty` and
  :class:`~isaaclab_tasks.core.locomotion.mdp.survival_success_rate`, so ``Isaac-Ant`` and
  ``Isaac-Humanoid`` run under ``--frontend warp``.

Changed
^^^^^^^

* Changed the warp locomotion environment to resolve ``joint_gears`` by joint name expression,
  matching the stable ``LocomotionDirectEnv``. This drops the Newton-only restriction that the
  previous backend-keyed lookup imposed. Joints the table does not match keep a unit gear, as they do
  in the manager-based action and reward terms.
* Changed the warp locomotion environment to implement the same MDP as the stable direct and
  manager-based ant and humanoid tasks, so ``--frontend warp`` trains against the same problem. It
  now observes the feet joint wrenches, randomizes the joint state on reset, scales the continuous
  reward terms by the environment step interval, weighs the energy and joint-limit penalties by the
  per-joint gear ratio, and applies the death cost as a one-off terminal penalty.
* **Breaking:** Renamed the multi-word robot names in the experimental Warp locomotion environment
  IDs to CamelCase (``-`` is reserved for task-name aspects), keeping the ``-Warp-v0`` suffix. For
  example ``Isaac-Velocity-Flat-Anymal-C-Warp-v0`` → ``Isaac-Velocity-Flat-AnymalC-Warp-v0`` and
  ``Isaac-Velocity-Flat-Unitree-Go2-Warp-v0`` → ``Isaac-Velocity-Flat-UnitreeGo2-Warp-v0``
  (similarly ``AnymalB``, ``AnymalD``, ``UnitreeA1``, ``UnitreeGo1``).
* Changed experimental Newton task presets to rely on iterative MuJoCo Warp
  line search.
* **Breaking:** Removed the ``*_PLAY`` environment configuration classes and the ``-Play`` gym task
  registrations. Play-mode overrides are now defined by overriding ``play_mode`` on the training
  environment configuration and are applied automatically by the play scripts. Use the training task
  id with ``play.py``, and pass ``--train_env_cfg`` to play the training configuration as-is.
* **Breaking:** Changed the package layout to mirror :mod:`isaaclab_tasks.core`
  (``isaaclab_tasks_experimental.core.<task>``), replacing the previous
  ``manager_based``/``direct`` split. Update imports of the old paths to the
  ``core`` equivalents (e.g. ``isaaclab_tasks_experimental.core.cartpole.mdp``).
* Changed the direct Warp env modules and classes to the ``<task>_warp_env`` /
  ``<Name>WarpEnv`` convention so ``--frontend warp`` resolves them by name:
  renamed ``ant_env_warp`` to ``ant_warp_env`` and ``InHandManipulationWarpEnv``
  (module ``inhand_manipulation_warp_env``) to ``ReorientDirectWarpEnv``
  (module ``reorient_warp_env``).

Removed
^^^^^^^

* Removed ``config/extension.toml`` Kit extension manifest. Inter-package dependencies are now
  declared via PEP 508 ``file:`` references in ``[project.dependencies]`` of ``pyproject.toml``,
  ensuring standalone pip installs resolve local checkouts without a package index.
* **Breaking:** Removed all manager-based ``*-Warp-v0`` task registrations —
  ``Isaac-Cartpole-Warp-v0``, ``Isaac-Humanoid-Warp-v0``, ``Isaac-Ant-Warp-v0``,
  ``Isaac-Reach-Franka-Warp-v0``, ``Isaac-Reach-Franka-Warp-Play-v0``, and the
  velocity variants (``Isaac-Velocity-Flat-<Robot>-Warp-v0`` and their
  ``-Warp-Play-v0`` forms) — together with their environment configurations.
  Run the stable task ids with ``--frontend warp`` and
  ``presets=newton_mjwarp`` instead, e.g.
  ``--task Isaac-Velocity-Flat-AnymalD --frontend warp presets=newton_mjwarp``.
* **Breaking:** Removed the duplicated direct warp task registrations
  ``Isaac-Cartpole-Direct-Warp-v0``, ``Isaac-Ant-Direct-Warp-v0``,
  ``Isaac-Humanoid-Direct-Warp-v0``, and
  ``Isaac-Reorient-Cube-Allegro-Direct-Warp-v0`` together with their
  duplicated environment configurations; the frontend resolves their Warp
  environment classes by the mirrored naming convention, with
  ``warp_entry_point`` available as an optional override. Run the stable task
  ids with ``--frontend warp`` and ``presets=newton_mjwarp`` instead, e.g.
  ``--task Isaac-Cartpole-Direct --frontend warp presets=newton_mjwarp``.
* Removed the unregistered rough velocity warp configurations; rough-terrain
  warp tasks remain unsupported until :class:`~isaaclab.terrains.TerrainImporter`
  gains Warp APIs.

Fixed
^^^^^

* Fixed Warp reorientation goal-marker instances appearing across environment
  scene partitions.
* Fixed the Warp orientation-error twins reporting a smaller rotation error than the stable
  terms for non-unit quaternions, by computing the angle as ``2*atan2(|xyz|, |w|)`` instead of
  ``2*acos(|w|)``.
* Fixed the warp locomotion environment not logging ``Metrics/success_rate``, which both stable
  workflows report. The rate is now reduced on device and exposed as a tensor view, so the
  computation stays CUDA-graph capturable.

* Fixed the warp locomotion environment terminating one step earlier than the stable tasks and
  treating a torso below the negative termination height as a fall.
* Fixed the Warp reorientation reset sampling hand joint positions around the
  lower joint limit instead of between the lower and upper limits, matching the
  torch reorientation tasks.
* Used resolved callable defaults when constructing manager terms instead of duplicating defaults in constructors.
* Added the Warp implementation of ``feet_air_time_variance``, restoring Warp frontend support
  for Cassie and H1 tasks with the gait-symmetry reward enabled.
* Fixed the direct Warp Cartpole task to match the stable task's observations,
  reset ranges, termination condition, reward scaling, and scene configuration.
* Fixed the Warp Cartpole ``survival_success_rate`` twin to report the
  ``Metrics/success_rate`` value on-device instead of silently dropping the
  metric.
* Fixed ``Isaac-Humanoid-Direct`` under ``--frontend warp`` failing at env
  construction: the Warp locomotion env now resolves the per-physics-backend
  ``joint_gears`` dict (selecting the Newton ordering) like the stable
  ``LocomotionDirectEnv``, instead of passing the dict straight to ``wp.array``.
