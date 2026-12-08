* Fixed the dual-Franka shoelace task installing both laces displaced by the first environment's origin when the
  stage is not replicated (Kit-less Newton runs with more than one environment): the settled lace poses are now
  read in the frame of the source environment prim.
