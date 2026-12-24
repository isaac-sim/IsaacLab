* **Breaking:** Changed :class:`~isaaclab.assets.BaseArticulation` to raise a :class:`ValueError` at initialization
  when the physics backend reports the same name for several bodies, as Newton does for bodies that share a prim name.
  Rename the bodies in the asset so that every name is unique.
