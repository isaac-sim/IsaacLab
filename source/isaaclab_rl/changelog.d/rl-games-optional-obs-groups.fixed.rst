* Fixed :class:`~isaaclab_rl.rl_games.RlGamesVecEnvWrapper` raising a ``KeyError`` when explicit ``obs_groups``
  omit ``"states"`` or ``"obs"``. Missing keys now take the defaults used when ``obs_groups`` is None: ``policy`` as
  observations and ``critic``, when the environment provides it, as states. Unknown keys raise a ``ValueError``.
