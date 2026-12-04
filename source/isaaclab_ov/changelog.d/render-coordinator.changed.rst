* Changed ``OVRTXLidar`` to capture through the render context together with the cameras. An eager scene update
  steps the engine once for the lidars and the cameras of their renderer, where a lidar earlier in the scene stepped
  it first and each camera rendered again. The lidar no longer publishes before its update period expires in an
  eager scene update.
