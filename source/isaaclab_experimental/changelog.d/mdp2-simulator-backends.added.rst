* Added :class:`~isaaclab_experimental.envs.SimulatorBackend`, the simulation that an
  :class:`~isaaclab_experimental.envs.MDP2Env` runs a task on, with :class:`~isaaclab_experimental.envs.Capabilities`
  stating what CUDA graphs may hold of its work, and :attr:`~isaaclab_experimental.envs.MDP2EnvCfg.simulator` to run
  MDP2 tasks on simulations other than rigid-body scenes, without a simulation context or USD stage.
* Added :class:`~isaaclab_experimental.envs.InteractiveSceneBackend`, the rigid-body scene that MDP2 environments ran
  on, now behind the backend interface, and :class:`~isaaclab_experimental.simulators.AnalyticBackend`, unit point
  masses, as a reference backend.
