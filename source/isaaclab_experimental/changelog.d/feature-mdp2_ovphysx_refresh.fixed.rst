* Fixed :class:`~isaaclab_experimental.envs.MDP2RLEnv` on OvPhysX reading the asset state of the previous control
  step and resetting ended episodes to the state they ended in. The scene data now reads the asset data after each
  physics step and commit, since OvPhysX refreshes it from the simulation only when it is read.
