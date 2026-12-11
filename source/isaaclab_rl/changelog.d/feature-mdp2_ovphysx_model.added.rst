* Added logging of MDP2 environments to the RSL-RL runner: once per iteration, it logs
  :meth:`~isaaclab_experimental.envs.MDP2RLEnv.read_logs` in place of the logs of each step, and the images of
  :meth:`~isaaclab_experimental.envs.MDP2RLEnv.read_images`.
