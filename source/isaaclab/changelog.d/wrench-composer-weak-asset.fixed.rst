* Fixed :class:`~isaaclab.utils.wrench_composer.WrenchComposer` holding a strong reference to its asset,
  which formed a reference cycle that kept removed rigid objects, articulations and rigid object
  collections, and their GPU buffers, alive until a cyclic garbage collection. The composer now holds
  the asset weakly; the asset owns the composer and outlives it.
