* **Breaking:** Changed OVRTX cameras that request real-time path tracing, when created after OVRTX started with only
  Minimal available, to render in Minimal with a logged warning. Declare them in the configuration passed to
  :func:`~isaaclab.app.launch_simulation` to keep their mode.
