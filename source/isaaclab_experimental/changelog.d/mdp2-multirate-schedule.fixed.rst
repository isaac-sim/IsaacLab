* Fixed sensors of :class:`~isaaclab_experimental.envs.MDP2Env` with an ``update_period`` of a control step refreshing
  after its first physics step rather than its last, so that observations read stale data.
