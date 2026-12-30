* Fixed stale 2D pose and heading commands after state changes. Observations, rewards and recorders now read
  the same target relative to the robot's current pose. Save the value before stepping if you need it later.
  Heading and planar commands reuse their result until a pose update or target change.
