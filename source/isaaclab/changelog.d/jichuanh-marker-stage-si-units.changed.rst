* **Breaking:** Changed :func:`~isaaclab.sim.utils.prims.add_usd_reference` to raise a :class:`ValueError` when the
  stage authors no ``metersPerUnit``, which USD reads as centimeters, and the referenced file is in other units,
  instead of scaling the file by that fallback. Create a stage holding metres with
  :func:`~isaaclab.sim.utils.stage.create_private_stage`, or author the stage's units with
  :func:`pxr.UsdGeom.SetStageMetersPerUnit`.
