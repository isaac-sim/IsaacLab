* **Breaking:** Changed the :attr:`~isaaclab.sim.UsdFileCfg.scale` of a file in other units to apply on top of
  the conversion to the stage's units. Remove a ``scale`` that only undid the units on Isaac Lab 3.0. A file whose
  ``metersPerUnit`` contradicts its geometry now spawns at the size its metadata declares: correct the file's
  metadata.
* Changed :func:`~isaaclab.sim.utils.transforms.standardize_xform_ops` to leave the scale unchanged for a
  ``xformOp:scale:unitsResolve`` attribute outside ``xformOpOrder``, which has no effect in USD, instead of
  multiplying it into the scale.
* Changed :func:`~isaaclab.sim.utils.stage.create_new_stage` to declare the Z-up, meter and kilogram conventions
  of Isaac Lab stages, so that referenced files are converted to them.
