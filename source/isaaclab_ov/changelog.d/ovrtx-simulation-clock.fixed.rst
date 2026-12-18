* Advanced OVRTX camera sensor clocks and temporal effects using elapsed physics simulation time instead of
  visualization intervals. Camera renderers sharing an engine now share a clock, and repeated submissions
  without physics advancement use a zero time step.
