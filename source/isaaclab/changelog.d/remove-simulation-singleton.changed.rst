* Changed :class:`~isaaclab.sim.SimulationContext` to hold no global instance. Environments no longer raise when another
  simulation is open, and a simulation is kept until :meth:`~isaaclab.sim.SimulationContext.close`, also when the script
  drops it.
* Changed :meth:`~isaaclab.sim.SimulationContext.reset` and :class:`~isaaclab.scene.InteractiveScene` to work on the
  stage of their own simulation when another stage is the current one.
* Changed the :class:`~isaaclab.sim.SimulationContext` constructor to close the simulation when creating a visualizer
  fails.
* **Breaking:** Changed :attr:`~isaaclab.sensors.RayCaster.meshes` from a class variable to an attribute that the ray
  casters of one simulation share, so that simulations with a mesh at the same path do not mix them up. Read it from a
  sensor instead of the class.
* Changed :class:`~isaaclab.envs.ManagerBasedEnv` to initialize its events and managers on the stage of its own
  simulation.
