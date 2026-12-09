* Fixed USD references ignoring length and mass units by preparing geometry and standard USD physics values
  together before placement. A millimetre-authored asset now retains its physical size, mass, inertia, joint
  limits and drive gains in a metre stage. Caller transforms are applied after preparation. Files without
  authored units retain destination units; remove a ``scale`` that only compensated for missing conversion
  in Isaac Lab 3.0.
* Fixed :func:`~isaaclab.sim.utils.transforms.standardize_xform_ops` applying a ``xformOp:scale:unitsResolve`` op
  twice when it follows a scale op, applying a referenced one again when the prim is standardized again, and
  dropping the scale of a prim without a ``xformOp:scale`` op, such as one from a unitsResolve, single-axis scale
  or transform op. Superseded transform attributes are removed regardless of their operation suffix.
* Declared metre/kilogram units when creating an Isaac Lab stage, before any asset is imported.
