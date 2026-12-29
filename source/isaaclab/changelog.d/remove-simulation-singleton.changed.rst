* Changed :class:`~isaaclab.sim.SimulationContext` to hold no global instance. Environments no longer raise when another
  simulation is open, and a simulation is kept until :meth:`~isaaclab.sim.SimulationContext.close`, also when the script
  drops it.
* Changed :meth:`~isaaclab.sim.SimulationContext.reset` and :class:`~isaaclab.scene.InteractiveScene` to work on the
  stage of their own simulation when another stage is the current one.
* Changed the :class:`~isaaclab.sim.SimulationContext` constructor to close the simulation when creating a visualizer
  fails.
