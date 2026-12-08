* Changed :func:`~isaaclab.sim.utils.transforms.standardize_xform_ops` to leave the scale unchanged for a
  ``xformOp:scale:unitsResolve`` attribute outside ``xformOpOrder``, which has no effect in USD, instead of
  multiplying it into the scale. The attribute is still removed.
