* Added :func:`~isaaclab.sim.use_simulation`, which makes a simulation and its stage the current ones for a block, so
  that a process can build several simulations, each with no other current.
* Added :meth:`~isaaclab.sim.SimulationContext.close`, which closes a simulation whichever one is current.
