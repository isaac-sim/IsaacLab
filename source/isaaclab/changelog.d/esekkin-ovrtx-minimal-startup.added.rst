* Added Minimal-only OVRTX startup selection to launch preparation. When every OVRTX camera, including the Newton
  visualizer's RTX camera, renders in Minimal mode and no other OVRTX consumer is configured, OVRTX starts without
  real-time path tracing and path tracing, so it does not reserve their resources.
