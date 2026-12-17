* Changed :attr:`~isaaclab_rl.rsl_rl.RslRlSymmetryCfg.data_augmentation_func` to default to None, in which case the
  RSL-RL runner compiles the configured reflections with :func:`~isaaclab_rl.rsl_rl.compile_symmetry`. Runners built
  directly from ``to_dict(agent_cfg)`` instead of with ``create_rsl_rl_runner`` must set it themselves.
