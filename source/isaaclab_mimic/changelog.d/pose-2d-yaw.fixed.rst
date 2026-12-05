* Fixed ``HasPose.get_pose_2d`` reporting the z component of the rotation vector instead of the euler yaw when the
  entity also has roll or pitch, which skewed the heading used by navigation and the 2D transform used to place
  fixture occupancy maps.
