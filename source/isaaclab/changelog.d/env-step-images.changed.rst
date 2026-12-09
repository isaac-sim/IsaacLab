* Changed :class:`~isaaclab.envs.ManagerBasedEnv`, :class:`~isaaclab.envs.ManagerBasedRLEnv`, and
  :class:`~isaaclab.envs.DirectRLEnv` to clear ``extras["images"]`` at the start of each step and reset, like
  ``extras["final_obs"]``, so images a task publishes are logged once by RL libraries that read them, such as RSL-RL.
