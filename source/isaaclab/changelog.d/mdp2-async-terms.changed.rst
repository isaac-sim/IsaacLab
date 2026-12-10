* **Breaking:** Changed :func:`~isaaclab.sim.utils.stage.close_stage` to close one stage, the current one by default
  or the one it is given, where it cleared the stage cache and so closed the stages of every simulation. A simulation
  now closes its own stage. To close every cached stage as before, call ``UsdUtils.StageCache.Get().Clear()``.
