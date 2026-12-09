* Fixed the RSL-RL benchmark early-stop wrapper for ``rsl-rl-lib-extras`` 6.1, which leaves the runner
  iteration unset until the first update; it no longer saves ``model_None.pt`` or fails counting iterations.
