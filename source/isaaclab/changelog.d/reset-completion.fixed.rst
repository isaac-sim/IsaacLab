* Fixed automatic and visualizer resets publishing stale poses to cameras, observations, and post-reset recorders.
  Both reset sources now share one reset, forward, and render sequence without advancing actuator commands.
  Viewer resets preserve natural episode-completion accounting.
* Fixed frozen camera poses being read before reset events move their parents. The first capture refreshes only
  reset cameras, while preserving explicit pose writes and the cached poses of cameras that were not reset.
