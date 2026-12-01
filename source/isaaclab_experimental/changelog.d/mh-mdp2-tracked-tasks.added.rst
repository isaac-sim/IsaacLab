* Added ``tracked`` to :class:`~isaaclab_experimental.mdp2.TaskCfg` and :class:`~isaaclab_experimental.mdp2.Milestone`.
  A tracked subtask keeps its own progress, such as how often an object drops, but stays out of its parent's
  completion and score, so watching an event does not change what counts as success.
