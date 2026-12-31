Changelog
---------

.. towncrier release notes start

5.3.0 (2026-12-31)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`MDP2Env.recompose` to switch a running environment to another config, such as with an object and a
  reward added, at a control step or a full reset. A worker builds it while the environment steps.

Changed
^^^^^^^

* Batched cyclic garbage collection during MDP2 environment construction to reduce startup time.

Fixed
^^^^^

* Fixed :class:`~isaaclab_experimental.envs.MDP2Env` reading prims from the current stage instead of its own
  simulation's stage when it builds or updates a task.


5.2.4 (2026-12-30)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed floating-point rounding shifting aligned MDP2 and Warp environment episode limits by one step.


5.2.3 (2026-12-29)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed cyclic configuration references causing unbounded recursion during Warp frontend term discovery.


5.2.2 (2026-12-24)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed Kit reset rendering from the deprecated Warp environments. Camera sensors handle refresh after reset.


5.2.1 (2026-12-22)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Replaced the ``isaaclab_experimental.mdp2.uses`` constructors with typed terms: terms defined with
  :func:`~isaaclab_experimental.mdp2.typed_term`, such as ``mdp2.mdp.joint_pos_rel``, are called to construct their
  uses, and ``mdp2.mdp.reset_joints`` takes the term's ``offset`` and ``scale`` ranges.


5.2.0 (2026-12-19)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added config class roles and observation groups to :class:`~isaaclab_experimental.mdp2.TaskCfg`, converted by
  :meth:`~isaaclab_experimental.mdp2.TaskCfg.to_task_cfg`, and use constructors in
  :mod:`~isaaclab_experimental.mdp2.uses`.

Fixed
^^^^^

* Fixed :data:`~isaaclab_experimental.mdp2.mdp.bad_orientation` missing upside-down roots on the Torch backend
  when rounding pushed the projected gravity outside the domain of ``acos``.


5.1.3 (2026-12-18)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated experimental environments to call ``SimulationContext.step_visualization()``.


5.1.2 (2026-12-16)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Restricted reset state loading to tensors and other supported data types with ``weights_only=True``.


5.1.1 (2026-12-15)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed a CUDA graph capture failure caused by delayed cleanup of MDP2 reset state generators.


5.1.0 (2026-12-12)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added OvPhysX support to :data:`~isaaclab_experimental.mdp2.mdp.randomize_rigid_body_material`, for all the bodies
  of an asset, and a writable ``gravity_w`` scene field on OvPhysX, whose commits set the scene-wide gravity to that
  of the first committed world.
* Added :meth:`~isaaclab_experimental.envs.MDP2RLEnv.read_logs`, the mean of the logs over the steps since the last
  read. The environment reduces and sums its logs inside the step's CUDA graph, so logging does not sync the host.
* Added :attr:`~isaaclab_experimental.envs.MDP2RLEnvCfg.images` and
  :attr:`~isaaclab_experimental.envs.MDP2RLEnvCfg.image_interval`, camera images tiled by an
  :class:`~isaaclab.visualizers.ImageViewCfg`, which :meth:`~isaaclab_experimental.envs.MDP2RLEnv.read_images` renders
  on demand, at most once per interval.
* Added :attr:`~isaaclab_experimental.envs.MDP2EnvCfg.video_recorders`, which record videos of MDP2 environments as
  MDP1's do.
* Added the :mod:`~isaaclab_experimental.mdp2.mdp.metrics` terms, MDP1's command metrics and success rates:
  :data:`~isaaclab_experimental.mdp2.mdp.episode_mean`, :data:`~isaaclab_experimental.mdp2.mdp.reached`,
  :data:`~isaaclab_experimental.mdp2.mdp.below`, :data:`~isaaclab_experimental.mdp2.mdp.lin_vel_xy_command_error`, and
  :data:`~isaaclab_experimental.mdp2.mdp.ang_vel_z_command_error`.
* Added a build error for recorded quantities that log under one tag.
* Added a writable ``mesh_variant_ids`` field of rigid objects spawned with mesh variants on Newton, whose commit
  selects the variants of the masked worlds inside CUDA graphs, and the ``force_matrix_w`` field of contact sensors
  with filter objects, the total force against each filter object.
* Added :attr:`~isaaclab_experimental.mdp2.MDP.final_reset_writes`, the scene fields that the reset events write
  after their last inferred commit.
* Added the ``strata`` param of :data:`~isaaclab_experimental.mdp2.mdp.reset_to_states`, outputs that sort shared
  reset states into strata, whose categories the sampler draws equally often, and
  :attr:`~isaaclab_experimental.mdp2.mdp.ResetStates.stratum_probabilities`.
* Added ``strata`` and ``max_attempts_per_stratum`` to :class:`~isaaclab_experimental.mdp2.mdp.FromTask`, which
  share the generated states evenly over the strata of outputs, such as a reset strategy and an object's mesh variant,
  and :class:`~isaaclab_experimental.mdp2.mdp.FromSources`, which concatenates the shared states of several sources,
  such as one generator task per reset strategy.
* Added ``steps`` to :class:`~isaaclab_experimental.mdp2.mdp.FromTask`, control steps that its generator task
  simulates after each reset, with zero actions, such as to let an object settle or a gripper close: a termination
  at any step rejects the state.
* Added :meth:`~isaaclab_experimental.envs.InteractiveSceneData.simulate`, which advances the simulation by one
  control step, :meth:`~isaaclab_experimental.envs.InteractiveSceneData.update`, and
  :meth:`~isaaclab_experimental.envs.InteractiveSceneData.reset`, which resets the assets and sensors of the masked
  worlds, which the environment and reset state generators share.
* Added :attr:`~isaaclab_experimental.mdp2.Term.init_after_startup`, which runs a term's ``init`` hook after the
  startup events and their commit, and the ``commit`` argument of :func:`~isaaclab_experimental.mdp2.startup`, which
  commits the startup events' writes between them.
* Added :meth:`~isaaclab_experimental.envs.InteractiveSceneData.capture`, which captures runs of capturable work as
  CUDA graphs, and the scene data's ``writes_capturable``, ``reset_capturable`` and ``physics_capturable``, which say
  what a graph can capture on its scene. The environment and reset state generators share them.
* Added :class:`~isaaclab_experimental.mdp2.ExternalTerm`, a term whose calculation runs off the step, such as a world
  model, a teleoperation device, or a language model: the step waits for its result or holds the last one. As an
  action it stands in for the policy: it gives the columns of the actions that its outputs name, such as
  ``mdp2.actions.arm``, which the task's actions then apply as they do a policy's, and it may read cameras, of which
  it sees the frames that the last step rendered.
* Added :meth:`~isaaclab_experimental.envs.MDP2Env.post`, which runs a function where the next step starts, from any
  thread.
* Added :class:`~isaaclab_experimental.envs.MDP2SplitEnv`, which runs the subtasks of an
  :func:`~isaaclab_experimental.mdp2.split` in simulations of their own, so that a step can step some groups of
  worlds while the others stay as they are.
* Added :meth:`~isaaclab_experimental.envs.MDP2RLEnv.episode_log`, which returns the logs of the worlds' last
  finished episodes.

Changed
^^^^^^^

* **Breaking:** Removed ``MDP2RLEnv.episode_log``: a group of an :class:`~isaaclab_experimental.envs.MDP2SplitEnv` logs
  as any environment does, read with :meth:`~isaaclab_experimental.envs.MDP2RLEnv.read_logs`.
* Changed :data:`~isaaclab_experimental.mdp2.mdp.randomize_rigid_body_material` to draw one value per world and
  shape, as MDP1 does, optionally from ``num_buckets`` evenly spaced values of each range, so that PhysX, which holds
  at most 64000 materials, can create them all. It writes Newton's shape materials on the device, inside CUDA graphs,
  and the PhysX material view of the reset worlds only. The friction sets both the static and the dynamic friction.
* Changed the MDP builder to run hooks that take scene entities between the CUDA graphs on scenes whose commit cannot
  be captured, such as OvPhysX's, whose asset writes synchronize with the host.
* Changed :class:`~isaaclab_experimental.envs.InteractiveSceneData` to commit the joint and root state on every
  backend through the assets' ``write_*_to_sim_mask`` methods, instead of writing Newton's solver state itself.
* Changed :meth:`~isaaclab_experimental.envs.InteractiveSceneData.commit` to write each field with
  ``skip_forward`` and invalidate each written asset once, through ``invalidate_state_mask``.
* Changed :meth:`~isaaclab_experimental.envs.InteractiveSceneData.refresh` to read only the asset fields that terms
  bind, on backends that read asset data from the simulation when it is read, such as OvPhysX.
* Changed :data:`~isaaclab_experimental.mdp2.mdp.randomize_actuator_gains` to randomize the gains of explicit and
  Newton-executed actuator groups too, writing each group's gains where it keeps them: the solver's for implicit
  groups, the model's tensors for explicit ones, and the drive's ``kp`` and ``kd`` for Newton-executed ones, inside
  CUDA graphs on Newton, also as a reset event.
* Changed :data:`~isaaclab_experimental.mdp2.mdp.randomize_rigid_body_mass`,
  :data:`~isaaclab_experimental.mdp2.mdp.randomize_rigid_body_inertia` and
  :data:`~isaaclab_experimental.mdp2.mdp.randomize_rigid_body_com` to write through the assets' masked setters, so
  that they run inside CUDA graphs on Newton, also as reset events.
* **Breaking:** :attr:`~isaaclab_experimental.mdp2.Quantity.record` also takes the tag to log the quantity under, such
  as ``"Curriculum/adr"``; ``True`` logs it under ``Metrics/<name>`` as before. ``Op.record`` holds the tag, or ``None``.
* **Breaking:** Moved ``video_recorders`` from :class:`~isaaclab_experimental.envs.MDP2RLEnvCfg`, where it did nothing,
  to :class:`~isaaclab_experimental.envs.MDP2EnvCfg`.
* **Breaking:** The ``commit`` callback of :func:`~isaaclab_experimental.mdp2.reset` takes the scene fields to commit,
  those written since the last commit, and environments commit only
  :attr:`~isaaclab_experimental.mdp2.MDP.final_reset_writes` after a reset.
* Changed :data:`~isaaclab_experimental.mdp2.mdp.reset_to_states` to build its states after the startup events and
  their commit, as MDP1 resets do, so that generated states see the scene that the startup events randomized.
* Changed action terms to accept an ``init`` hook, such as to allocate the buffers that their hooks launch into at
  startup rather than in a CUDA graph. Action terms still cannot be random: a value drawn per episode is a command.
* Changed :class:`~isaaclab_experimental.mdp2.Reward` so that a world whose ``scale`` is 0 gets nothing from the term,
  even where its value is not finite, so that a scale can gate out worlds whose state broke, such as after a solver
  failure. Elsewhere the scale still multiplies the reward.
* Changed :class:`~isaaclab_experimental.mdp2.mdp.StateGenerator`, and so
  :class:`~isaaclab_experimental.mdp2.mdp.FromTask`, to replay its rolls as CUDA graphs from the second roll on, on
  scene data that captures, such as an environment's: one of the proposal and one of a control step, which each step
  replays. Its rejections stay on the device until the roll ends. Generator tasks must be safe to capture, as an
  environment's are; ``capture=False`` rolls them eagerly.
* Changed :data:`~isaaclab_experimental.mdp2.mdp.randomize_actuator_gains` to resolve the actuator groups and their
  gains through :func:`~isaaclab.envs.mdp.events.actuator_gain_groups` and
  :func:`~isaaclab.envs.mdp.events.actuator_group_gains`, as MDP1 does, and so to leave the joints of groups without
  PD gains, such as actuator networks, unchanged instead of raising.
* Changed :data:`~isaaclab_experimental.mdp2.mdp.randomize_rigid_body_material` to write through the physics
  backend's ``RigidBodyMaterialWriter``, which it selects with :func:`~isaaclab.envs.mdp.events.get_backend_events`
  as MDP1 does, and to take the simulation from the new ``sim`` of :class:`~isaaclab_experimental.mdp2.SceneData`
  instead of the simulation singleton.

Fixed
^^^^^

* Fixed :data:`~isaaclab_experimental.mdp2.mdp.randomize_rigid_body_com` on OvPhysX, which takes center of mass
  poses, by storing and writing the poses of the centers of mass instead of their positions.
* Fixed the first reset on OvPhysX after startup events that change centers of mass or masses, which left the
  views of the root state stale: the environment now refreshes the scene data after its startup events.
* Fixed the commit after the reset events, which committed every field that the reset events write again, so that
  it undid model changes of events after an inferred commit, such as masses that an event randomizes after
  another selects mesh variants.
* Fixed :class:`~isaaclab_experimental.envs.MDP2Env` capturing the physics with action terms that cannot be captured,
  which apply before every physics step: their host work then ran only at capture. The physics now runs between the
  graphs with such actions, as :func:`~isaaclab_experimental.mdp2.actions_capturable` tells.
* Fixed action terms of no columns whose hooks launch kernels in the Warp backend, which failed to slice their empty
  range of the actions: they now get an empty action of their own.
* Fixed ``randomize_rigid_body_material`` and ``prototype_groups`` of MDP2 reading the current simulation instead of
  the one of their scene.


5.0.0 (2026-12-11)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* **Breaking:** Removed the ``__del__`` methods of the deprecated ``ManagerBase``, ``ActionTerm`` and ``CommandTerm``
  in ``isaaclab_experimental.deprecated.managers``: a term's debug-visualization callback ends with the term, and the
  manager registers nothing. Subclasses drop their ``super().__del__()`` calls.
* Removed the Kit environment window and the ``manager_visualizers`` attribute from the deprecated Warp
  environments, matching :mod:`isaaclab.envs`.

Fixed
^^^^^

* Fixed the deprecation warning of ``rerender_on_reset`` containing ANSI color codes, which reached log files and
  pipes.


4.1.1 (2026-12-10)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Accounted for captured physics steps and checked asynchronous failures after the first graph replay as well as later replays.


4.1.0 (2026-12-09)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab_experimental.mdp2.ObservationGroup.shape`, which observes a concatenated group in a shape,
  such as stacked camera frames of shape ``(channels, height, width)`` for a convolutional policy.
* Added :data:`~isaaclab_experimental.mdp2.mdp.reset_joints`, which sets the joint state to its default times a
  uniform ``scale`` plus a uniform ``offset``, each a (position, velocity) pair of ranges.
* Added :attr:`~isaaclab_experimental.mdp2.Term.params`, defaults of params that a use may leave out, also for
  ``wp.func`` hooks.
* Added build errors for an input, output, or param that no hook of a term takes, which MDP2 silently dropped, so a
  misspelled param no longer leaves its default in place. Errors name the arguments the term takes.
* Added ``MISSING`` uses to MDP2 tasks: a base task leaves them for the tasks built on it to set, and the builder
  reports those left unset. :func:`~isaaclab_experimental.mdp2.compose` lets a later part fill them.
* Added :data:`~isaaclab_experimental.mdp2.MISSING`, :data:`dataclasses.MISSING` typed so that type checkers accept it
  as a placeholder in a task's dicts of uses and in config fields.
* Added :attr:`~isaaclab_experimental.mdp2.ObservationGroup.history_by_step` and
  :attr:`~isaaclab_experimental.mdp2.ObservationGroup.history_newest_first`, MDP1's ``history_order="time"`` and
  ``history_newest_first``: a concatenated group can hold its histories step by step, as
  ``(history_length, columns)``, and any group from the current step back. The spec's
  :class:`~isaaclab_experimental.mdp2.Columns` give the columns of the first step of a history in the buffer, the
  ``stride`` to the next step, and ``newest_first``, instead of ``size`` and the columns of the whole history.
* Added :meth:`~isaaclab_experimental.envs.MDP2Env.checkpoint` and :meth:`~isaaclab_experimental.envs.MDP2Env.restore`,
  with :func:`~isaaclab_experimental.mdp2.checkpoint` and :func:`~isaaclab_experimental.mdp2.restore`, so that a resumed
  training run continues its curricula: they keep :data:`~isaaclab_experimental.mdp2.steps` and the term state declared
  :attr:`~isaaclab_experimental.mdp2.State.checkpoint`, which the ``difficulty_scheduler``, ``step_threshold``, and
  ``terrain_levels`` curricula declare.
* Added :attr:`~isaaclab_experimental.mdp2.Reward.scale`, a field of one value per world that multiplies the reward,
  so that a curriculum ramps a reward the way it scales observation noise, and
  :data:`~isaaclab_experimental.mdp2.mdp.interpolate`, which ramps a value with a curriculum. The
  :data:`~isaaclab_experimental.mdp2.mdp.difficulty_scheduler` also keeps its ``fraction``, the mean difficulty over
  ``max_difficulty`` before ``min_progress`` holds it back, as MDP1's ``difficulty_frac``.
* Added :data:`~isaaclab_experimental.mdp2.steps`, the control steps since the MDP started, which resets keep, and
  :data:`~isaaclab_experimental.mdp2.mdp.step_threshold`, a reset event whose ``fraction`` turns from 0 to 1 at each
  world's first reset after a number of steps, like MDP1's ``modify_reward_weight``.
* Added the :data:`~isaaclab_experimental.mdp2.mdp.terrain_levels` terrain curriculum, which demotes each world
  below its own ``demote_distance``, and the :data:`~isaaclab_experimental.mdp2.mdp.distance_from_origin` and
  :data:`~isaaclab_experimental.mdp2.mdp.commanded_distance` terms, with writable ``env_origins`` and the
  ``level_origins`` of generated terrains in the MDP2 scene data.
* Added ray casters to the MDP2 scene data, as ``pos_w`` and ``ray_hits_w``, and the
  :data:`~isaaclab_experimental.mdp2.mdp.height_scan` observation term.
* Added :data:`~isaaclab_experimental.mdp2.mdp.joint_deviation_l2`, the sum of the squared deviations of the joint
  positions from their defaults, as MDP1's ``joint_deviation_l2``.
* Added the ``joint_vel_limits`` field of articulations, the solver's joint speed limits, to the scene data of MDP2
  environments.
* Added ``episode_streams`` to :class:`~isaaclab_experimental.envs.MDP2EnvCfg` and
  :meth:`~isaaclab_experimental.mdp2.MDPBuilder.finalize`, which numbers episodes in the order they start and restarts
  a world's random streams at each reset from the number of the episode it starts, so that episode ``k`` draws the
  same values in whichever world runs it, at any number of worlds, as Isaac Lab Arena's variations do. Resets take
  ``options={"episode_number": k}`` to rerun episodes from ``k``, and episode records gain an ``episode_number``
  column to join runs on. Episode records are in double precision, which holds episode numbers above 2**24.
* Added OvPhysX support to :class:`~isaaclab_experimental.envs.MDP2RLEnv`. OvPhysX synchronizes its scene reads and
  writes, so its scene writes, commits, and renders run between the CUDA graphs of a step, and its scene data reads
  the asset data after each physics step and commit, which OvPhysX refreshes only when read.
  :class:`~isaaclab_experimental.mdp2.SceneSchema` states whether a graph can capture the scene's commit.

Changed
^^^^^^^

* Changed :data:`~isaaclab_experimental.mdp2.mdp.image_rgb` to observe a camera's RGB image channel first as
  ``float32``, scaled to [0, 1] and normalized by a ``mean`` and ``std`` per channel, as convolutional policies take
  it, instead of the ``uint8`` image as it is.
* Changed :class:`~isaaclab_experimental.envs.MDP2Env` to render the cameras and observe after the resets, so that new
  episodes start with their own images at one render per step. ``Step.OBSERVE`` follows ``Step.RENDER`` at the end of
  :attr:`~isaaclab_experimental.envs.MDP2EnvCfg.step`, ``ResetStep.RENDER`` and ``ResetStep.OBSERVE`` are removed,
  and only observations may read cameras. With ``compute_final_obs``, the cameras also render before the evaluation.
* Changed :func:`~isaaclab_experimental.mdp2.evaluate` to no longer observe, except the final observations, and
  :func:`~isaaclab_experimental.mdp2.observe` to observe every world, filling the histories of the masked worlds, which
  start new episodes. Observation histories are rings indexed by the steps that ``evaluate`` counts, so observing
  again rewrites the same observations. Update hooks of observation terms run in ``observe``, in every world.
* Renamed ``mdp2.mdp.joint_pos_out_of_manual_limit`` to
  :data:`~isaaclab_experimental.mdp2.mdp.joint_pos_out_of_bounds`, after its ``bounds`` parameter, to tell it apart
  from terms that read the asset's own limits.
* Changed :meth:`~isaaclab_experimental.mdp2.MDPBuilder.add_observation` to take the group's settings as a
  keyword-only :class:`~isaaclab_experimental.mdp2.ObservationGroup` instead of ``concatenate`` and ``shape``.

Removed
^^^^^^^

* Removed the MDP2 terms ``reset_joints_by_offset`` and ``reset_joints_by_scale`` in favor of
  :data:`~isaaclab_experimental.mdp2.mdp.reset_joints` with ``offset`` or ``scale``.

Fixed
^^^^^

* Fixed :data:`~isaaclab_experimental.mdp2.mdp.joint_pos_target_l2` to wrap each joint's error from the target to
  ``[-pi, pi]``, as MDP1's term does, so that a joint that turned a full revolution, such as Cartpole's pole, is not
  penalized as far from its target. The error is wrapped rather than the position, so targets near ``pi`` work too.
* Fixed the type of the ``inputs`` of MDP2 term uses: it accepts any mapping, and scene entities as well as selectors.
* Fixed uses that read a tunable param of another term's defaults failing to build, as the term's use did not provide
  it.


4.0.1 (2026-12-04)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed MDP2 to read :attr:`~isaaclab.actuators.ActuatorBase.capturable` from each actuator instance, so it refuses a
  network actuator whose network Torch runs because Warp-NN cannot.


4.0.0 (2026-12-03)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the MDP2 field ``mdp2.time_out``, whether a time-out was reached this step.
* Added ``clip``, and scales and clip ranges by element name pattern, to
  :class:`~isaaclab_experimental.mdp2.DirectAction`.
* Added the MDP2 scene fields ``body_com_vel_w`` of articulations, and ``force`` and ``torque`` of joint wrench
  sensors.
* Added support for LSTM and MLP actuator networks that Newton runs to MDP2 environments.
* Added the MDP2 terms :data:`~isaaclab_experimental.mdp2.mdp.heading_velocity_command_steered_on_resample`,
  ``body_incoming_wrench``, ``feet_air_time_positive_biped``, ``feet_air_time_variance``, ``feet_slide``,
  ``track_ang_vel_z_world_exp``, ``track_lin_vel_xy_yaw_frame_exp``, ``position_command_error``,
  ``orientation_command_error``, ``pose_command_success`` and ``is_terminated_before_time_out``.
* Added cameras to :class:`~isaaclab_experimental.envs.MDP2Env`: their data types are scene fields that terms read,
  such as ``camera.rgb``, and the environment renders them once per control step at
  :attr:`~isaaclab_experimental.envs.Step.RENDER`, inside the step's CUDA graph.
  :attr:`~isaaclab_experimental.envs.ResetStep.RENDER` renders them again after resets.
* Added :class:`~isaaclab_experimental.mdp2.ObservationGroup`, whose ``concatenate=False`` keeps a buffer per term,
  with the term's own shape and element type, such as ``uint8`` images, observed as a dict of tensors, and
  :data:`~isaaclab_experimental.mdp2.mdp.image_rgb`.
* Added :class:`~isaaclab_experimental.mdp2.Action`, action terms whose hooks turn their columns of the action into
  writes, and :data:`~isaaclab_experimental.mdp2.mdp.binary_joint_position`, a binary gripper command with a
  threshold. A Python hook takes ``mask``, the worlds where the action applies.
* Added :func:`~isaaclab_experimental.mdp2.compose`, which merges partial task configs, such as those of a scene, an
  embodiment, and a task, in order.
* Added tasks of tasks to MDP2: a :class:`~isaaclab_experimental.mdp2.TaskCfg` may say when it is ``done`` (with
  ``hold``, ``score``, and ``final``) and hold named subtasks, which run together
  (:func:`~isaaclab_experimental.mdp2.compose`, with ``require``), one after another
  (:func:`~isaaclab_experimental.mdp2.sequence`), or in their own worlds (:func:`~isaaclab_experimental.mdp2.split`).
  :class:`~isaaclab_experimental.mdp2.Milestone` is a task with only a completion. The uses of a task of a sequence run
  while it does, and restart when it starts. A subtask reads its own fields by name, as a task that runs alone does:
  its commands, quantities, term state, tunable values, and progress. Terms read the progress of every task, such as
  ``mdp2.progress.grasp.done``, and :class:`~isaaclab_experimental.envs.MDP2RLEnv` logs it as ``Progress/<task>`` and
  records the step at which each task was done.
* Added :meth:`~isaaclab_experimental.mdp2.MDP.spec`, which names the columns of the action and of the observation
  buffers, with the names of their elements, such as joint names, and
  :meth:`~isaaclab_experimental.mdp2.MDP.action_mask` and :meth:`~isaaclab_experimental.mdp2.MDP.observation_mask`,
  which give the columns each world takes and writes.
* Added :data:`~isaaclab_experimental.mdp2.mdp.joint_pos_normalized`, :data:`~isaaclab_experimental.mdp2.mdp.is_true`,
  and :data:`~isaaclab_experimental.mdp2.mdp.one_hot`.
* Added an episode budget to :class:`~isaaclab_experimental.envs.MDP2RLEnv` for evaluation, ``episode_budget``: worlds
  stop starting episodes once the budget is spent, and every episode is recorded on the device, with the quantities
  marked ``Quantity(record=True)``, in :meth:`~isaaclab_experimental.envs.MDP2RLEnv.episode_records`.
* Added OptiX cameras to :class:`~isaaclab_experimental.envs.MDP2Env`: cameras with
  :class:`~isaaclab_newton.renderers.NewtonOptixRendererCfg` render between the CUDA graphs of a step, since OptiX
  refits its acceleration structures on the host.
* Added runtime values to MDP2: a param or reward weight declared :class:`~isaaclab_experimental.mdp2.Tunable` holds
  one value per world, which :func:`~isaaclab_experimental.mdp2.tune` and
  :meth:`~isaaclab_experimental.envs.MDP2Env.tune` change at each world's next reset or from the next step, while
  captured steps keep replaying, leaving the other values as they are. Terms read a param as a field,
  :func:`~isaaclab_experimental.mdp2.tunable`, and each world counts the tunings that took effect, recorded as
  ``revision``.
* Added ``when`` to MDP2 term uses: a reward, termination, observation, command, or interval event runs only in the
  worlds where a field, such as a mode command, was positive at the start of the step, and restarts its state, timer,
  command, and history where it turns on. ``when=mdp2.Tunable(True)`` is a switch per world that
  :func:`~isaaclab_experimental.mdp2.tune` turns on and off.
* Added ``repeat`` to MDP2 tasks: a task that repeats counts its completions as ``mdp2.progress.<task>.count``, such as
  the drops of an object, and restarts with its subtasks and uses once its completion no longer holds.
  :class:`~isaaclab_experimental.envs.MDP2RLEnv` records the count of every episode.
* Added actions to the tasks of an MDP2 sequence: each task writes its actions while it runs, and actions of the same
  name share their columns of the action, so that one policy drives every task.
* Added :class:`~isaaclab_experimental.mdp2.ActionRate` to MDP2 actions: an action at ``ActionRate.CONTROL`` applies
  once per control step, before the physics steps, such as an embedded whole-body controller or inverse kinematics,
  and one at ``ActionRate.PHYSICS``, the default, before every physics step.
  :func:`~isaaclab_experimental.mdp2.process_actions` runs the former.
* Added nested splits to MDP2: a :func:`~isaaclab_experimental.mdp2.split` may be a step of a sequence, and several
  subtasks that split divide the same worlds, such as robots and terrains, each world running the subtask of its
  share of each.
* Added :func:`~isaaclab_experimental.mdp2.choice`, which draws one subtask per episode and world at the reset, by
  weights, for multi-task learning: only the drawn subtask's uses run, and ``Progress/<task>`` logs its success over
  the worlds that drew it.
* Added :func:`~isaaclab_experimental.mdp2.rename`, which binds a part of a task to other scene entities, so that a
  part can run twice, such as two arms. Uses of subtasks that run together get columns of their own, named with the
  subtask's name, as in ``left.joint_pos``; uses of subtasks that take turns share the columns of their name.
* Added start events to MDP2, ``EventMode.START``: an event writes the scene when its task starts, at the reset or,
  for a task of a sequence or a choice, or one that repeats, during the episode, where the scene commits it.
* Added :meth:`~isaaclab_experimental.envs.MDP2Env.update_task`, which replaces the task of a running environment on
  the same scene, such as with a reward added, and :func:`~isaaclab_experimental.mdp2.migrate`, which carries over the
  state, random streams, and tunable values of the uses that both tasks have; other reward weights and params are the
  new task's.
* Added variations to the MDP2 library, :func:`~isaaclab_experimental.mdp2.mdp.variation`: a reset event that draws a
  value per world, such as how far a drawer is open, writes it to a scene field, and records it per episode, drawn
  :class:`~isaaclab_experimental.mdp2.mdp.Uniform` (in a tunable range), from a
  :class:`~isaaclab_experimental.mdp2.mdp.Choice`, or replayed in the order of the resets with
  :class:`~isaaclab_experimental.mdp2.mdp.Replay`, independent of the number of worlds.
* Added :data:`~isaaclab_experimental.mdp2.mdp.resting_on`, one where an object rests on another by its contact force
  in a cone and its speed, like Arena's ``object_on_destination``, for a milestone with ``hold``.
* Added sharing of uses across the tasks of an MDP2 sequence or choice: uses that the tasks define alike run as one,
  while any of these tasks runs, so that their state and observation histories carry on from one task to the next.
* Added ``isaaclab_experimental.mdp2.mdp.reset_to_states``, an MDP2 reset event that resets worlds to reset states
  stored in a :class:`~isaaclab.envs.reset.ResetStateBuffer` and drawn by a
  :class:`~isaaclab.envs.reset.ResetStateSampler`, per world, per group of worlds (``groups``, such as
  ``prototype_groups``, which groups worlds by the object they spawned), or shared across worlds. Its ``source`` is
  ``FromTask``, which generates the states with a generator task, ``FromFile``, or ``FromTensors``;
  ``StateGenerator`` binds a generator task to the scene and proposes reset states one roll at a time.
* Added ``cache`` to :class:`~isaaclab_experimental.mdp2.TermContext`, so init hooks can build host objects that the
  use's Python hooks reuse.
* Added recording, pinning, and saving to ``reset_to_states``: ``RecordVisited`` stores states that the worlds visit
  during training, ``default_reset_probability`` keeps a fraction of the default resets, and ``get_reset_states``
  returns a ``ResetStates`` to inspect, pin, or save. Only episodes that ended, by the ``terminated`` and
  ``time_out`` inputs, are credited, not those reset by hand.
* Added scheduling of reset events' ``update`` hooks once per step after the rewards. ``reset_to_states`` restores
  its scene outputs where it is scheduled and its command outputs in its ``reset`` hook, after the commands resample,
  so that a restored command stands.
* Added carrying the cache of the uses that both tasks have, with the same params, bound fields, and worlds, in
  :func:`~isaaclab_experimental.mdp2.migrate`, so that host objects that an init hook built, such as reset states,
  survive a task update.
* Added scoping of event outputs to the commands of the task that defines the event, as for inputs, so that a
  subtask's ``reset_to_states`` restores the subtask's goal, taken from the generator's goal of the same name.
* Added ``tracked`` to :class:`~isaaclab_experimental.mdp2.TaskCfg` and :class:`~isaaclab_experimental.mdp2.Milestone`.
  A tracked subtask keeps its own progress, such as how often an object drops, but stays out of its parent's
  completion and score, so watching an event does not change what counts as success.
* Added :meth:`~isaaclab_experimental.envs.MDP2RLEnv.episode_events`, which returns, with an episode budget and
  ``record_episode_events``, a row per time each repeating task was done, with its world, episode, and step, such as
  each time an object dropped.
* Added ``repeat`` and ``tracked`` to :func:`~isaaclab_experimental.mdp2.sequence`, for an event of several steps,
  such as a lift then a drop.

Changed
^^^^^^^

* **Breaking:** Changed :attr:`~isaaclab_experimental.envs.MDP2EnvCfg.task` to one task: a task that splits the
  worlds between tasks is :func:`~isaaclab_experimental.mdp2.split`, which replaces the list of tasks and
  ``task_worlds``. Migrate
  ``task=[WALK, STAND], task_worlds=[3072, 1024]`` to
  ``task=mdp2.split(walk=WALK, stand=STAND, worlds={"walk": 3072, "stand": 1024})``.
* **Breaking:** Changed :meth:`~isaaclab_experimental.mdp2.MDPBuilder.add_task` to take one task per builder:
  combine tasks with :func:`~isaaclab_experimental.mdp2.compose` and add the result once.
* **Breaking:** Changed the observation columns of MDP2 world configs: observations of the same name share their
  columns, as wide as the widest, and each name has its own, instead of each world config's observations starting at
  the first column.
* **Breaking:** Changed the action columns of MDP2 world configs: actions of the same name share their columns, as wide
  as the widest, as observations do, and the last actions hold zero in the columns a world does not take, which
  :meth:`~isaaclab_experimental.mdp2.MDP.action_mask` gives. This replaces the narrow copies of the last actions and
  ``MDP.narrow_action_dims``.
* Changed the order of an MDP2 reset: reset events run before the progress of the tasks restarts, so that they read
  the progress of the episode that ended, such as a curriculum over milestones. ``MDP.interval_writes`` is now
  :attr:`~isaaclab_experimental.mdp2.MDP.step_writes`, which also holds the writes of start events.
* **Breaking:** Changed ``Quantity(log=True)`` to ``Quantity(record=True)``: a recorded quantity is reduced per episode,
  logged as ``Metrics/<name>`` and recorded in the episode records of an episode budget. With an episode budget,
  ``done`` stays whether an episode ended, and the environment resets only the worlds that restart.
* Changed the actuators that MDP2 environments accept: any capturable Isaac Lab actuator
  (:attr:`~isaaclab.actuators.ActuatorBase.capturable`) and any actuator that Newton runs, instead of a fixed list of
  actuator types. Where Newton cannot capture one, such as a network loaded from a TorchScript checkpoint, the physics
  and the scene reset run between the graphs.
* Changed :class:`~isaaclab_experimental.envs.MDP2Env` to capture its steps through the physics backend
  (:meth:`~isaaclab.physics.PhysicsManager.capture`) instead of a Newton function: a backend that cannot capture its
  step steps between the MDP's graphs. Replayed steps now count their physics steps and advance the simulation time.
* Changed :class:`~isaaclab_experimental.envs.MDP2Env` to raise a ``ValueError`` on a physics backend other than
  Newton, instead of capturing writes that the backend synchronizes or reading stale state.
* Changed ``MDP2EnvCfg.verify_capture`` on physics without a reproducible mode to check the MDP alone, with the physics
  step replaced by nothing, bitwise, instead of comparing to a relative tolerance.
* Changed :class:`~isaaclab_experimental.envs.MDP2Env` to render only the cameras that some term of the task reads.
* Changed :class:`~isaaclab_experimental.envs.MDP2RLEnv` to keep its episode statistics in one generated kernel
  inside the captured step, instead of about 15 Torch operations per step, and to sum them once per step for
  ``extras["log"]``: about 15 to 35 µs less per step at 4,096 worlds. Without a time limit, rewards are logged per
  second of each episode rather than as zero, and the progress of a task is averaged over the last finished episodes
  of the worlds that have it, for a task of a choice of those that drew it, rather than over every world.

Deprecated
^^^^^^^^^^

* Deprecated the Warp environments that ``--frontend warp`` runs in favor of MDP2, and moved them, with their
  managers, terms, and utilities, to ``isaaclab_experimental.deprecated``. Building one with the frontend emits a
  :class:`FutureWarning` that points to MDP2.

Fixed
^^^^^

* Reset surface grippers with the selected MDP2 worlds. Discard captured MDP2 steps before closing scene grippers and stopping physics.
* Fixed :data:`~isaaclab_experimental.mdp2.mdp.randomize_rigid_body_mass` scaling the inertias from before the
  startup events: an inertia offset from :data:`~isaaclab_experimental.mdp2.mdp.randomize_rigid_body_inertia` that
  ran before it was lost. It now scales the inertias at its first call, as MDP1 does.


3.1.0 (2026-11-19)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :mod:`isaaclab_experimental.mdp2`, an experimental MDP that compiles declarative task configs into an
  immutable :class:`~isaaclab_experimental.mdp2.MDP` with :class:`~isaaclab_experimental.mdp2.MDPBuilder`, and runs
  it through the functional :func:`~isaaclab_experimental.mdp2.startup`,
  :func:`~isaaclab_experimental.mdp2.apply_actions`, :func:`~isaaclab_experimental.mdp2.evaluate`,
  :func:`~isaaclab_experimental.mdp2.reset`, and :func:`~isaaclab_experimental.mdp2.observe`. A
  :class:`~isaaclab_experimental.mdp2.TaskCfg` binds terms to scene fields and to the MDP's own fields
  (:attr:`~isaaclab_experimental.mdp2.commands`, :attr:`~isaaclab_experimental.mdp2.quantities`,
  :attr:`~isaaclab_experimental.mdp2.last_action`, :func:`~isaaclab_experimental.mdp2.term_state`) as actions,
  observations, rewards, terminations, commands, startup, reset, and interval events, and
  :class:`~isaaclab_experimental.mdp2.Quantity` uses that terms share. The builder can describe, validate, and
  reorder the schedule within each phase, and reports every error at once.
* Added term backends: batched Torch hooks, and Warp hooks that are either ``wp.func`` s for one world, fused into a
  few generated kernels per runtime function, or functions that launch kernels themselves. A Warp MDP runs the Torch
  hooks of terms without Warp ones between its kernels. Terms may keep per-world or shared
  :class:`~isaaclab_experimental.mdp2.State`, filled once by an ``init`` hook and optionally persistent across
  episodes, and random terms draw from per-world streams that are bitwise identical on both backends. Python hooks
  may take scene entities bound as inputs, such as ``inputs={"robot": robot}``, to call their methods, and keep host
  objects in ``cache``; terms with ``capturable=False`` run on the host between the CUDA graphs.
* Added :meth:`~isaaclab_experimental.mdp2.MDPBuilder.replicate`, and task lists in
  :class:`~isaaclab_experimental.envs.MDP2EnvCfg` with ``task_worlds``, to run different task configs in different
  worlds of one scene. Uses the configs share run once, the others only in their worlds, reward weights are per
  world, uses that the configs define differently share their state, and actions and observations are padded to the
  widest config.
* Added :class:`~isaaclab_experimental.envs.MDP2Env` and :class:`~isaaclab_experimental.envs.MDP2RLEnv`, which run an
  MDP2 task on a Newton interactive scene with the Gym interface of the manager-based environments. Resets are masks
  over the worlds, so every step after the first replays as CUDA graphs, physics included, on both backends: one
  graph, or graphs around the work that cannot be captured. A step is the list ``step`` of built-in work
  (:class:`~isaaclab_experimental.envs.Step`, and :class:`~isaaclab_experimental.envs.ResetStep` for resets), into
  which :class:`~isaaclab_experimental.envs.Stage` s insert user work anywhere, and ``verify_capture`` checks that captured steps compute what uncaptured ones do.
  Reset events write scene fields in place, including fixed-base root poses and gravity, and the scene commits them
  before an event that reads derived fields, such as body poses, or that takes an entity they wrote. A
  commit tells the solver which worlds changed where a field is its own state, and passes the writes through the
  assets' ``write_*_to_sim_mask`` methods otherwise, such as for ball joints and joint velocities, whose writers keep
  joint accelerations right. Fields that the simulation computes are
  read-only.
  ``extras["log"]`` holds per-term episode statistics and logged quantities, and with ``compute_final_obs``,
  ``extras["final_obs"]`` holds the observations of the worlds that ended before their reset, which the generated
  kernels write as they observe. A world that terminates is not truncated. Articulations must have implicit, ideal
  PD, or DC motor actuators, whose resets can be replayed in CUDA graphs. ``MDP2RLEnvCfg.play_mode`` caps the worlds and
  removes observation noise for the play scripts, as MDP1 does.
* Added :mod:`isaaclab_experimental.mdp2.mdp`, built-in terms with the names of their MDP1 counterparts: joint, root,
  and command observations with noise, clipping, scaling, and history; velocity tracking, regularization, contact,
  and air-time rewards; terminations; velocity, heading, and pose commands; joint and root reset and push events;
  startup randomization of mass, center of mass, inertia, material, actuator gains, and joint parameters; and the
  :data:`~isaaclab_experimental.mdp2.mdp.difficulty_scheduler` curriculum.

Changed
^^^^^^^

* Changed ``isaaclab_experimental`` to depend on ``isaaclab_newton``, which
  :class:`~isaaclab_experimental.envs.MDP2Env` uses to capture its steps as CUDA graphs.


3.0.0 (2026-11-11)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Removed ``InteractiveSceneWarp``. :class:`~isaaclab.scene.InteractiveScene` now resets every asset
  and sensor from ``env_mask``; the Warp environments use it directly.


2.0.0 (2026-11-03)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Removed the implicit observation computation before Warp RL post-step recorder callbacks.
  Capture runs before automatic reset. Custom terms needing observations must request them explicitly
  from the observation manager; ``env.obs_buf`` is no longer refreshed for recorder dispatch.


1.0.0 (2026-10-29)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Reused core Warp mask resolution and selected memory writes in environment and joint-action paths.
* **Breaking:** Import ``resolve_1d_mask`` from ``isaaclab.utils.warp.memory``; the experimental re-export has been removed.


0.3.1 (2026-10-28)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the Warp observation manager to skip the group-level
  :attr:`~isaaclab.managers.ObservationGroupCfg.history_newest_first` setting when parsing observation terms,
  matching the stable observation manager.


0.3.0 (2026-10-27)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Reused core Warp mathematics in observation, reward, and termination terms instead of importing solver-owned equations.

Deprecated
^^^^^^^^^^

* Deprecated ``ObservationTermCfg.modifiers`` in favor of ``ObservationTermCfg.tensor_processors``.
  Retained the legacy field with a targeted warning and forwarding during manager initialization.
  Setting both fields now raises ``ValueError`` to prevent silently overriding either pipeline.
* Deprecated ``isaaclab_experimental.utils.modifiers``, ``ModifierBase``, and ``ModifierCfg`` in favor of
  ``isaaclab_experimental.utils.tensor_processors``, ``TensorProcessor``, and ``TensorProcessorCfg``.
  Preserved legacy imports and serialized callable paths with an import-time deprecation warning.


0.2.7 (2026-10-10)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed Warp observation manager initialization failing on the group-level ``history_order`` setting.


0.2.6 (2026-10-03)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed ``[INFO]`` messages printed by the Warp environments and the manager call switch to
  ``logger.info``.


0.2.5 (2026-10-01)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Used resolved callable defaults when constructing manager terms instead of duplicating defaults in constructors.


0.2.4 (2026-09-30)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Added the Warp implementation of ``base_height_l2``, restoring Warp frontend support for
  Unitree Go2 tasks with the base-height reward enabled.


0.2.3 (2026-09-28)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Used the shared indexed fill operation for environment and circular-buffer resets.
* Changed ``seed()`` of the Warp environments to no longer seed Replicator; the Replicator event terms seed it
  with ``env.cfg.seed``.
* Changed ``render()`` with ``render_mode="rgb_array"`` in the Warp environments to warn and return ``None``,
  matching the core environments. Use ``VideoRecorderCfg`` on ``env_cfg.video_recorders`` to capture frames.


0.2.2 (2026-09-20)
~~~~~~~~~~~~~~~~~~

Deprecated
^^^^^^^^^^

* Deprecated the Warp-specific IO descriptor APIs. They remain available for
  compatibility and will be removed in Isaac Lab 3.2. LEAPP is the recommended
  alternative for supported RSL-RL/PyTorch deployments but does not currently
  replace Warp-first descriptor export.


0.2.1 (2026-08-14)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the Warp-frontend ``ActionTerm``, ``CommandTerm`` and ``DirectRLEnvWarp`` debug
  visualization toggles to register their callbacks through the simulation context's visualization
  marker registry instead of the deprecated Kit ``IApp.get_post_update_event_stream`` API, matching
  their non-experimental counterparts.

Fixed
^^^^^

* Fixed debug visualization failing in kitless mode. Enabling it raised
  ``ModuleNotFoundError: No module named 'omni.kit'`` because ``omni.kit.app`` was imported inside
  the toggle. The registry path has no Kit dependency.

* Fixed ``CommandTerm.set_debug_vis`` raising ``AttributeError`` whenever a command term
  implemented debug visualization. It guarded on ``SimulationContext.has_omniverse_visualizer()``,
  which does not exist, so the call failed before any callback was registered.


0.2.0 (2026-08-13)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added Warp MDP twins for :class:`~isaaclab.envs.mdp.is_terminated_term` and
  :func:`~isaaclab.envs.mdp.pose_command_success`, so ``Isaac-Reach-Franka`` and
  ``Isaac-Reach-UR10`` run under ``--frontend warp``.
* Added :meth:`~isaaclab_experimental.envs.frontend.WarpFrontend.check_compatibility`, which
  reports why an environment configuration cannot run on the Warp frontend instead of raising,
  so several configurations can be surveyed in one pass.
* Added :attr:`~isaaclab_experimental.managers.TerminationManager.term_dones_wp`, exposing the
  per-term done buffer to reward terms that aggregate a subset of termination terms.

Fixed
^^^^^

* Fixed the Warp :func:`~isaaclab_experimental.envs.mdp.pose_command_success` twin disagreeing
  with the stable term's orientation error for non-unit quaternions, by computing the angle as
  ``2*atan2(|xyz|, |w|)`` instead of ``2*acos(|w|)``. Both arguments scale with the quaternion,
  so the angle is now norm-invariant and environments near the configured
  ``orientation_success_threshold`` are classified the same way as on the stable path.


0.1.5 (2026-07-29)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :meth:`~isaaclab_experimental.envs.DirectRLEnvWarp.step` and
  :meth:`~isaaclab_experimental.envs.DirectRLEnvWarp.reset` to store observations in
  ``obs_buf``.


0.1.4 (2026-07-25)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :mod:`isaaclab_experimental.envs.frontend` runtime selector and
  :meth:`isaaclab_experimental.managers.SceneEntityCfg.from_stable` used by
  ``--frontend=warp`` to adapt stable cfgs onto the warp runtime.
* Added name-based resolution of direct-task warp env classes: ``--frontend=warp``
  resolves a stable direct task's ``<task>_direct_env:<Name>Env`` to the mirrored
  ``<task>_warp_env:<Name>WarpEnv`` and constructs it with the stable cfg. No
  parallel registration is needed; a ``warp_entry_point`` kwarg is honored as an
  optional override for classes that cannot follow the convention. The resolved
  twin is verified against the task's cfg (via the warp env's ``cfg`` annotation),
  so a stable env class shared by several tasks — e.g. ``ReorientDirectEnv``,
  which serves both the Allegro and Shadow hands — never silently runs one
  variant's warp env for another; a mismatch is a hard error.
* Added observation-noise conversion to the warp frontend: stable noise cfgs
  (constant/uniform/gaussian) swap to their warp-native twins during cfg
  adaptation; cfgs without a twin (class-based noise models, customized or
  tensor-valued parameters) are a hard error instead of being silently
  ignored. The Warp observation manager rejects non-warp noise cfgs and
  plumbs the shared per-env RNG state to function-style noise kernels.
* Added warp adapters for the stable
  :class:`~isaaclab.envs.mdp.events.randomize_rigid_body_material` and
  :class:`~isaaclab.envs.mdp.events.randomize_rigid_body_mass` startup event
  terms, so tasks using them run under ``--frontend=warp`` with randomization
  active.
* Added deterministic warp twin resolution: a stable symbol's twin is looked
  up on the mirrored experimental package tree (``isaaclab.* ↔
  isaaclab_experimental.*``, ``isaaclab_tasks.* ↔
  isaaclab_tasks_experimental.*``); missing twins are collected and reported
  in one failure. No registration is needed.

Changed
^^^^^^^

* Changed :class:`~isaaclab_experimental.envs.ManagerBasedRLEnvWarp` to adapt
  its configuration in ``__init__`` via
  :meth:`~isaaclab_experimental.envs.frontend.WarpFrontend.adapt_cfg`, so
  registered warp task variants can derive from stable configurations instead
  of duplicating them.
* Changed the experimental warp ``RewardManager`` to merge dictionaries
  returned by class-based reward term ``reset()`` into its episode-log extras
  (persistent Warp buffer views, CUDA-graph safe); used to report
  ``Metrics/success_rate`` under ``--frontend warp``.

Fixed
^^^^^

* Fixed :class:`~isaaclab_experimental.envs.ManagerBasedRLEnvWarp` to probe
  :meth:`~isaaclab.sim.SimulationContext.has_active_visualizers` after the
  ``get_setting`` API was reshaped.


0.1.3 (2026-07-24)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed ``config/extension.toml`` Kit extension manifest. Inter-package dependencies are now
  declared via PEP 508 ``file:`` references in ``[project.dependencies]`` of ``pyproject.toml``,
  ensuring standalone pip installs resolve local checkouts without a package index.


0.1.2 (2026-06-11)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed a crash (``AttributeError: 'dict' object has no attribute 'split'``) when
  launching the experimental Warp environments
  (:class:`~isaaclab_experimental.envs.ManagerBasedRLEnvWarp`,
  :class:`~isaaclab_experimental.envs.DirectRLEnvWarp`) with a Kit visualizer
  requested (e.g. ``--visualizer kit``). The environments now resolve the active
  visualizer through :meth:`~isaaclab.sim.SimulationContext.has_active_visualizers`
  and the :attr:`~isaaclab.sim.SimulationContext.is_rendering` property, matching the
  stable environments, instead of parsing the ``/isaaclab/visualizer`` settings node
  (which is a dictionary) as a string.


0.1.1 (2026-06-04)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the experimental packages eagerly importing backend modules (``pxr``,
  ``omni``, ``carb``, ``isaacsim``, ``scipy``) at import time, which crashed when
  a warp task's env config was loaded before ``SimulationApp`` was launched. The
  ``managers``, ``envs``, ``envs.mdp`` and ``envs.mdp.actions`` packages now use
  ``lazy_export`` with ``.pyi`` stubs, and the MDP term leaf modules guard runtime
  types (``Articulation``, ``InteractiveScene``, ``ContactSensor``, action terms)
  under ``TYPE_CHECKING`` with string ``class_type`` references.


0.1.0 (2026-06-02)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added support for :attr:`~isaaclab.managers.EventTermCfg.resample_interval_on_reset` in the
  experimental Warp-first event manager, allowing ``"interval"`` event terms to keep their
  per-environment timer across resets while still firing asynchronously per environment.

Fixed
^^^^^

* Fixed the Warp gravity kernels behind
  :func:`~isaaclab_experimental.envs.mdp.projected_gravity` and
  :func:`~isaaclab_experimental.envs.mdp.flat_orientation_l2` to read per-env
  gravity and normalize it, instead of reading env 0's vector. Per-env gravity
  randomization is now respected by the observation and the flat-orientation
  reward on the Newton backend.


0.0.5 (2026-05-18)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :mod:`isaaclab_experimental.utils` package exports so its utility
  modules appear in API documentation.


0.0.4 (2026-05-12)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Pre-create renderer backends in
  :class:`~isaaclab_experimental.envs.ManagerBasedEnvWarp` and
  :class:`~isaaclab_experimental.envs.DirectRLEnvWarp` by invoking
  :meth:`~isaaclab.scene.InteractiveScene.initialize_renderers` after scene
  construction so that renderer backend creation order is deterministic and
  front-loaded before the first
  :meth:`~isaaclab.sim.SimulationContext.reset`.


0.0.3 (2026-04-27)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated the Warp-graphable MDP terms and the Warp inhand-manipulation env to read
  asset/sensor data via the explicit :attr:`~isaaclab.utils.warp.ProxyArray.warp`
  accessor when the value flows into a ``wp.launch`` call (or a sim-write helper that
  forwards to one). Affected modules:
  :mod:`isaaclab_experimental.envs.mdp.observations`,
  :mod:`isaaclab_experimental.envs.mdp.rewards`,
  :mod:`isaaclab_experimental.envs.mdp.terminations`,
  :mod:`isaaclab_experimental.envs.mdp.events`,
  :mod:`isaaclab_experimental.envs.mdp.actions.joint_actions`, and
  :mod:`isaaclab_tasks_experimental.direct.inhand_manipulation.inhand_manipulation_warp_env`.
  The previous code relied on ``ProxyArray``'s ``__cuda_array_interface__`` bridge,
  which works but is not explicit. No behavior change.
* Replaced ``wp.to_torch(asset.data.joint_pos).shape[1]`` in
  :class:`~isaaclab_experimental.managers.ObservationManager` with
  ``asset.data.joint_pos.shape[1]`` — :class:`~isaaclab.utils.warp.ProxyArray` forwards
  ``shape``, so the round-trip through ``wp.to_torch`` is no longer needed.


0.0.2 (2026-03-16)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :class:`~isaaclab_experimental.envs.DirectRLEnvWarp` not being recognized by
  RL library wrappers (e.g. :class:`~isaaclab_rl.rl_games.RlGamesVecEnvWrapper`) that
  check for :class:`~isaaclab.envs.DirectRLEnv` via ``isinstance``. Changed base class
  from :class:`gym.Env` to :class:`~isaaclab.envs.DirectRLEnv`; all methods are
  overridden so behavior is unchanged.


0.0.1 (2026-01-01)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Initial release of the ``isaaclab_experimental`` package.
