* Fixed resets requested from a visualizer or the UI being reported as terminated in
  :class:`~isaaclab.envs.ManagerBasedRLEnv`, :class:`~isaaclab.envs.DirectRLEnv` and
  :class:`~isaaclab.envs.DirectMARLEnv`. They are now reported as truncated without changing the task's
  termination and timeout buffers used by reset-time metrics and curricula.
