* **Breaking:** Changed :class:`~isaaclab.assets.BaseArticulation` to raise a :class:`ValueError` at initialization
  when two rigid bodies of the asset share a prim name. PhysX renamed the repeated name (``base_link_0``) and Newton
  kept it, so one body name selected different bodies on each backend. Rename the bodies in the USD asset so that
  every name is unique.
