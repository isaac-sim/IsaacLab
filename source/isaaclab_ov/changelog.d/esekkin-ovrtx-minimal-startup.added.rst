* Added Minimal-only OVRTX startup: when every OVRTX consumer is a Minimal camera of the scene, clone preparation
  starts the native engine without real-time path tracing and path tracing, so it does not reserve their memory.
  A later simulation that needs other modes first releases the resources OVRTX retained.
