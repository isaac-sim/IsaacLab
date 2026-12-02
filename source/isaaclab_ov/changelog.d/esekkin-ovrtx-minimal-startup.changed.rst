* **Breaking:** Rejected OVRTX cameras that need real-time path tracing, and OVRTX lidars, created after OVRTX started
  with only Minimal available, instead of letting OVRTX render them in Minimal. Declare them in the configuration
  passed to :func:`~isaaclab.app.launch_simulation`.
