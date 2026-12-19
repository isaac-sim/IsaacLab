* Added :meth:`SimulationContext.make_current` to restore an open simulation and its USD stage after building another simulation.
* Added thread-local simulation selection with :meth:`SimulationContext.isolated` and optional deferral of
  cyclic garbage collection when closing a simulation.
