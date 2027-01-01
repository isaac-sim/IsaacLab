* Fixed camera images rendered from an old pose when the body that carries the camera moved between resets and
  :attr:`~isaaclab.sensors.CameraCfg.update_latest_camera_pose` was left at its default. Every image is now rendered
  from the current camera pose, which :attr:`~isaaclab.sensors.CameraData.pos_w` reports.
