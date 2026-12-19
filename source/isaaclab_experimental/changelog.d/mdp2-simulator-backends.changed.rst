* Changed :attr:`~isaaclab_experimental.envs.MDP2EnvCfg.scene` to be optional (``None`` by default), since a config
  may give a :attr:`~isaaclab_experimental.envs.MDP2EnvCfg.simulator` instead. ``MDP2Env.sim`` and ``MDP2Env.scene``
  are now properties of the rigid-body backend, and raise :class:`AttributeError` for other simulators.
