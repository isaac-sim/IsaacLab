* Fixed :class:`~isaaclab_tasks.contrib.deploy.mdp.ResetSampledConstantNoiseModel` sampling one scalar per
  environment and copying it to every component, so the gear assembly ``gear_shaft_pos`` noise only moved the shaft
  along the ``(1, 1, 1)`` diagonal. Each component now gets its own noise, per-component tensor ranges no longer raise
  a shape error on reset, and the ``scale`` operation multiplies the data by the sampled factor instead of zeroing it.
  Its ``reset`` also accepts ``env_mask``, matching the base :class:`~isaaclab.utils.noise.NoiseModel`.
