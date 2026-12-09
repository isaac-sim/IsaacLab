* Changed :func:`~isaaclab.sim.utils.transforms.standardize_xform_ops` to leave the scale unchanged for a
  ``xformOp:scale:unitsResolve`` attribute outside ``xformOpOrder``, which has no effect in USD, instead of
  multiplying it into the scale.
* Selected variants before unit conversion, which snapshots that composition without modifying source files.
  Assets already in destination units keep live references and variants. Non-matching units on skeletal or
  backend-specific physics assets now require conversion in the authoring pipeline; up-axis differences still
  warn without conversion.
