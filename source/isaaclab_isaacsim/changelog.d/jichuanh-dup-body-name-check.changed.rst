* **Breaking:** Changed :class:`~isaaclab_isaacsim.assets.Articulation` to raise a :class:`ValueError` at initialization when
  two rigid bodies of the asset share a prim name. Rename the bodies in the USD asset so that every name is unique.
