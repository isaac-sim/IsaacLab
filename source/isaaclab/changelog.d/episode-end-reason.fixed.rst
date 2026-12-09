* Fixed resets requested from a visualizer or the UI being reported as terminated in
  :class:`~isaaclab.envs.ManagerBasedRLEnv`, :class:`~isaaclab.envs.DirectRLEnv` and
  :class:`~isaaclab.envs.DirectMARLEnv`. They are now reported as truncated, so learners bootstrap the cut-off
  episodes instead of treating them as terminal states.
