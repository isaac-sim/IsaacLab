* Fixed removed rigid objects, articulations and rigid object collections, with their GPU buffers, staying alive until
  a cyclic garbage collection. Their wrench composers now keep only the asset's data instead of the asset.
