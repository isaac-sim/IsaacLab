* **Breaking:** Removed ``SimulationContext.instance()``. Use the simulation of the environment, scene or asset, such as
  ``env.sim``, or :meth:`~isaaclab.sim.SimulationContext.from_stage` in functions that work on a USD stage.
* **Breaking:** Removed ``SimulationContext.clear_instance()``. Call :meth:`~isaaclab.sim.SimulationContext.close` on
  the simulation instead.
