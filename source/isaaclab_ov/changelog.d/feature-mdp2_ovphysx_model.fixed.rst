* Fixed the root state writers of :class:`~isaaclab_ov.assets.Articulation` and
  :class:`~isaaclab_ov.assets.RigidObject` refreshing their cached root state from the simulation before writing
  it. A stale cache overwrote the input when it was the asset's own data buffer, and the refresh cost a read.
