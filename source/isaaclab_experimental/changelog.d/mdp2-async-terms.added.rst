* Added :class:`~isaaclab_experimental.mdp2.ExternalTerm`, a term whose calculation runs off the step, such as a world
  model, a teleoperation device, or a language model: the step waits for its result or holds the last one.
* Added :meth:`~isaaclab_experimental.envs.MDP2Env.post`, which runs a function where the next step starts, from any
  thread.
* Added :class:`~isaaclab_experimental.envs.MDP2SplitEnv`, which runs the subtasks of an
  :func:`~isaaclab_experimental.mdp2.split` with ``separate=True`` in simulations of their own, so that a step can step
  some groups of worlds while the others stay as they are.
* Added :meth:`~isaaclab_experimental.envs.MDP2RLEnv.episode_log`, which returns the logs of the worlds' last
  finished episodes.
