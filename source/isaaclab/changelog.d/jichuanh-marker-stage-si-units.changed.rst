* **Breaking:** Changed :func:`~isaaclab.sim.utils.stage.create_new_stage` to leave the current stage and the USD
  stage cache unchanged unless ``set_current=True`` is passed, so a stage a component builds for itself no longer
  replaces the simulation's stage. Pass ``set_current=True`` where the code then works on the current stage, such
  as spawning without a ``stage`` argument.
* **Breaking:** Changed :func:`~isaaclab.sim.utils.prims.add_usd_reference` to raise a :class:`ValueError` when the
  stage authors no ``metersPerUnit``, which USD reads as centimeters, and the referenced file is in other units,
  instead of scaling the file by that fallback. Create a stage holding metres with
  :func:`~isaaclab.sim.utils.stage.create_new_stage`, or author the stage's units with
  :func:`pxr.UsdGeom.SetStageMetersPerUnit`.
