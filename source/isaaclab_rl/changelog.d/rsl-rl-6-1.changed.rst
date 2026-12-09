* Bumped the RSL-RL dependency to ``rsl-rl-lib-extras`` 6.1.0.0. Resumed runs now continue at the
  iteration after the loaded checkpoint instead of repeating it, and the RND ``weight_schedule.final_value``
  is scaled by the environment step ``dt`` like ``weight``.
