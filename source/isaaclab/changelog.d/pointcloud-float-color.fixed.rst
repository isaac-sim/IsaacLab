* Fixed :func:`~isaaclab.sensors.camera.utils.create_pointcloud_from_rgbd` truncating a constant color given as
  floats to integers, which turned colors in the range [0, 1] black.
