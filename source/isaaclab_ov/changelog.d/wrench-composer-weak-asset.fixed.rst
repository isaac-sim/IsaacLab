* Fixed removed rigid objects, articulations and rigid object collections staying alive until a
  cyclic garbage collection by letting their wrench composers borrow the asset weakly.
