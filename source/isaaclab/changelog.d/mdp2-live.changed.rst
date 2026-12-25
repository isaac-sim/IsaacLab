* Changed :meth:`SimulationContext.instance` to return the current simulation of the calling thread. Pass the simulation
  to other threads, or call :meth:`SimulationContext.make_current` in them.
