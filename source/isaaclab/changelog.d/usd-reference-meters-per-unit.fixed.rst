* Fixed USD files spawned with :class:`~isaaclab.sim.UsdFileCfg` ignoring their ``metersPerUnit``: a file authored
  in millimeters now keeps its size and placement in meters instead of growing 1000 times, and a requested ``scale``
  applies on top of the unit conversion: remove a ``scale`` that only undid the units on Isaac Lab 3.0. A warning
  names the physics values and the up axis that stay unconverted.
* Fixed :func:`~isaaclab.sim.utils.transforms.standardize_xform_ops` applying a ``xformOp:scale:unitsResolve`` op
  twice when it follows a scale op, applying a referenced one again when the prim is standardized again, and
  dropping the scale of a prim without a ``xformOp:scale`` op, such as one from a unitsResolve, single-axis scale
  or transform op. Superseded transform attributes are removed regardless of their operation suffix.
