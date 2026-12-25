* Added :meth:`SimulationContext.make_current` to restore an open simulation and its USD stage after building another
  simulation, and the ``collect`` argument of :meth:`SimulationContext.close` to defer cyclic garbage collection.
