* Added :meth:`~isaaclab_experimental.envs.MDP2Env.checkpoint` and :meth:`~isaaclab_experimental.envs.MDP2Env.restore`,
  with :func:`~isaaclab_experimental.mdp2.checkpoint` and :func:`~isaaclab_experimental.mdp2.restore`, so that a resumed
  training run continues its curricula: they keep :data:`~isaaclab_experimental.mdp2.steps` and the term state declared
  :attr:`~isaaclab_experimental.mdp2.State.checkpoint`, which the ``difficulty_scheduler``, ``step_threshold``, and
  ``terrain_levels`` curricula declare.
