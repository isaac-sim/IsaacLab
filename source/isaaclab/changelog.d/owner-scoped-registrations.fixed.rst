* Fixed removed rigid objects, articulations, rigid object collections and actuator collections staying alive, with
  their GPU buffers, until a cyclic garbage collection, and removed entities keeping their physics callbacks and
  initializing again on the next reset.
