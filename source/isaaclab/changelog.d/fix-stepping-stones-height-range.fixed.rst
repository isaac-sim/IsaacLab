* Fixed :func:`~isaaclab.terrains.height_field.hf_terrains.stepping_stones_terrain` sampling stone heights one
  vertical step too low, so stones could sit below ``-stone_height_max`` and never reached ``stone_height_max``.
  Clear cached terrains that use this sub-terrain to regenerate them.
