* **Breaking:** Changed :func:`~isaaclab.sim.utils.stage.close_stage` to close one stage, the current one by default
  or the one it is given, where it cleared the stage cache and so closed the stages of every simulation. A simulation
  now closes its own stage. To close every cached stage as before, call ``UsdUtils.StageCache.Get().Clear()``.
* **Breaking:** Changed :class:`~isaaclab.sim.SimulationContext` to make each new context the current one, where it
  raised while another existed, so that a process can hold several simulations and give each to its scene.
  :meth:`~isaaclab.sim.SimulationContext.clear_instance` closes the current one.
* Changed :class:`~isaaclab.sim.SimulationContext` to make a new stage when there is no current stage, or when the
  current simulation is on it, where it took the first stage of the stage cache, such as one that a converter cached.
