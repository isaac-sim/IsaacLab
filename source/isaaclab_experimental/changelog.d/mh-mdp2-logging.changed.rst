* **Breaking:** :attr:`~isaaclab_experimental.mdp2.Quantity.record` also takes the tag to log the quantity under, such
  as ``"Curriculum/adr"``; ``True`` logs it under ``Metrics/<name>`` as before. ``Op.record`` holds the tag, or ``None``.
* **Breaking:** Moved ``video_recorders`` from :class:`~isaaclab_experimental.envs.MDP2RLEnvCfg`, where it did nothing,
  to :class:`~isaaclab_experimental.envs.MDP2EnvCfg`.
* **Breaking:** ``extras["log"]`` of :class:`~isaaclab_experimental.envs.MDP2RLEnv` holds the same tensors at every
  step, which the captured step updates in place, instead of new ones. A learner that keeps them across steps must
  copy them, or read their means with :meth:`~isaaclab_experimental.envs.MDP2RLEnv.read_logs`.
* **Breaking:** Removed ``MDP2RLEnv.episode_log``: a group of an :class:`~isaaclab_experimental.envs.MDP2SplitEnv` logs
  as any environment does, read with :meth:`~isaaclab_experimental.envs.MDP2RLEnv.read_logs`.
