* Changed :func:`~isaaclab.sim.utils.stage.close_stage` to release only the current stage from the stage cache. It
  used to clear the cache, which also closed the stages of other simulations.
