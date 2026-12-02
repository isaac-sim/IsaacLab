* **Breaking:** Demoted OVRTX cameras that request real-time path tracing to Minimal mode, with a logged warning, when
  they are created after OVRTX started with only Minimal available. Declare them in the configuration passed to
  :func:`~isaaclab.app.launch_simulation` to keep their mode.
