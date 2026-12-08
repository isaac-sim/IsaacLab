* Fixed :func:`~isaaclab.sim.utils.transforms.standardize_xform_ops` applying a ``xformOp:scale:unitsResolve`` op
  twice when it follows a scale op, applying a referenced one again when the prim is standardized again, and
  dropping the scale of a prim without a ``xformOp:scale`` op, such as one from a unitsResolve, single-axis scale
  or transform op.
