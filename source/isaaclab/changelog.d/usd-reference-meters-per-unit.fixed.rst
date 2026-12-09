* Fixed USD files referenced with :func:`~isaaclab.sim.utils.prims.add_usd_reference`, which includes those spawned
  with :class:`~isaaclab.sim.UsdFileCfg`, ignoring their ``metersPerUnit`` and ``kilogramsPerUnit`` since Isaac Lab
  3.0. A file in millimeters keeps its size, placement, mass, inertia, joint limits and drive gains in a meter
  stage again. As with the Omniverse Metrics Assembler in Isaac Lab 2.3, a ``xformOp:scale:unitsResolve`` op on
  the referencing prim converts the file's geometry, and the file stays referenced and unchanged.
* Fixed :func:`~isaaclab.sim.utils.transforms.standardize_xform_ops` applying a ``xformOp:scale:unitsResolve`` op
  twice when it follows a scale op, applying a referenced one again when the prim is standardized again, and
  dropping the scale of a prim without a ``xformOp:scale`` op, such as one from a unitsResolve, single-axis scale
  or transform op. Superseded transform attributes are removed regardless of their operation suffix.
