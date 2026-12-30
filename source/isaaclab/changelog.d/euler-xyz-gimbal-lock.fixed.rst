* Fixed ``euler_xyz_from_quat`` losing the remaining rotation at gimbal lock (pitch ±π/2). Torch and Warp assign that rotation to roll and set yaw to zero.
