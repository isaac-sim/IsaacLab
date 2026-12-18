* Fixed the train, play and export entry points for environment configs that give a ``simulator`` instead of a
  ``scene``: ``--num_envs``, the run summary, and the export flows now read and set the simulator's number of
  environments, through :func:`~isaaclab_rl.entrypoints.common.env_num_envs` and
  :func:`~isaaclab_rl.entrypoints.common.set_env_num_envs`.
