* Deprecated :meth:`~isaaclab.sim.SimulationContext.instance`. Use the simulation of the environment, scene or asset,
  such as ``env.sim``, or :meth:`~isaaclab.sim.SimulationContext.from_stage` in functions that work on a USD stage. It
  now returns the simulation of the calling thread's current stage, so pass the simulation to other threads.
* Deprecated :meth:`~isaaclab.sim.SimulationContext.clear_instance`. Use :meth:`~isaaclab.sim.SimulationContext.close`
  instead.
