* Fixed :func:`~isaaclab.terrains.height_field.hf_terrains.discrete_obstacles_terrain` sampling obstacle widths four
  pixels apart and never at the maximum of ``obstacle_width_range``, and raising a ``ValueError`` when both ends of the
  range fall on the same pixel. Every whole-pixel width in the range is now used. Terrains generated with this
  sub-terrain changed; clear the terrain cache to regenerate them.
