* Fixed :class:`~isaaclab.utils.wrench_composer.WrenchComposer` holding a strong reference to an asset
  that owns it, which formed a reference cycle that kept removed rigid objects, articulations and rigid
  object collections, and their GPU buffers, alive until a cyclic garbage collection. The composer can
  now borrow its asset weakly through ``WrenchComposer(..., borrow=True)``; standalone composers keep
  owning their asset.
