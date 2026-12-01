* **Breaking:** Rejected OVRTX cameras that need real-time path tracing, and OVRTX lidars, when they are created
  after OVRTX started with only Minimal available, instead of letting OVRTX render them with Minimal only.
  Declare every camera and lidar in the configuration passed to :func:`~isaaclab.app.launch_simulation` so
  OVRTX starts with the render modes they need.
