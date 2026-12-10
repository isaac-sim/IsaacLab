* Fixed :class:`~isaaclab_tasks.contrib.deploy.mdp.ResetSampledConstantNoiseModel` sampling one scalar per
  environment and copying it to every component, so the gear assembly ``gear_shaft_pos`` noise only moved the shaft
  along the ``(1, 1, 1)`` diagonal. It now reuses :class:`~isaaclab.utils.noise.NoiseModelWithAdditiveBias`, so each
  component gets its own noise, per-component tensor ranges no longer raise a shape error on reset, and ``reset``
  accepts ``env_mask``. Its configuration now rejects non-``"add"`` operations, which were previously incorrect.
