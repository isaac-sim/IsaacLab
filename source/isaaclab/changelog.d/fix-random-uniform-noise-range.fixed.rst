* Fixed :func:`~isaaclab.terrains.height_field.hf_terrains.random_uniform_terrain` sampling heights above the maximum
  of ``noise_range`` when the range is not a multiple of ``noise_step``. Clear cached terrains that use such a range
  to regenerate them.
