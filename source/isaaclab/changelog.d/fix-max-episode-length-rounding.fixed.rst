* Fixed :attr:`~isaaclab.envs.ManagerBasedRLEnv.max_episode_length`, :attr:`~isaaclab.envs.DirectRLEnv.max_episode_length`
  and :attr:`~isaaclab.envs.DirectMARLEnv.max_episode_length` being one step too long when the episode length is a
  multiple of the step time that does not divide exactly in floating point, e.g. 121 instead of 120 steps for
  ``episode_length_s=3.6`` with ``sim.dt=0.005`` and ``decimation=6``.
