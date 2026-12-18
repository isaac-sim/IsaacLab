* Added :attr:`~isaaclab.envs.ManagerBasedRLEnvCfg.step_fn` for caller-defined steps, shared ``step_physics`` for
  backend action and decimation batching, and :func:`~isaaclab.envs.step_without_reset` for recording workflows that
  capture and export an episode before resetting it.
