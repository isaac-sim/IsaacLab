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
