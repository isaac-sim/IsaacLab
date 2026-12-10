* Added OvPhysX support to :data:`~isaaclab_experimental.mdp2.mdp.randomize_rigid_body_material`, for all the bodies
  of an asset, and a writable ``gravity_w`` scene field on OvPhysX, whose commits set the scene-wide gravity to that
  of the first committed world.
* Added :meth:`~isaaclab_experimental.envs.MDP2RLEnv.read_logs`, the mean of the logs over the steps since the last
  read. The environment reduces and sums its logs inside the step's CUDA graph, so logging neither syncs the host nor
  copies per step, and ``extras["log"]`` holds views of the last step's values.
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
