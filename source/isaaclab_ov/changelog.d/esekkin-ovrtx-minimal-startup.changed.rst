* **Breaking:** Rejected OVRTX cameras that need real-time path tracing after OVRTX started with only Minimal
  available, instead of letting OVRTX render them in Minimal mode. Declare every camera in the configuration
  passed to :func:`~isaaclab.app.launch_simulation` so OVRTX starts with the render modes it needs.
