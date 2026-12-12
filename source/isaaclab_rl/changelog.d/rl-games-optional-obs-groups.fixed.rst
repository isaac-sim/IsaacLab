* Fixed :class:`~isaaclab_rl.rl_games.RlGamesVecEnvWrapper` raising a ``KeyError`` when explicit ``obs_groups``
  omit ``"states"`` or ``"obs"``. Missing ``"obs"`` now defaults to the ``policy`` group, as in the RL-Games
  export, missing ``"states"`` means no privileged groups, and unknown keys raise a ``ValueError``.
