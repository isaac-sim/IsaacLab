* Added :meth:`~isaaclab.sensors.Camera.get_render_poses`, from which renderers take the current camera poses.
* Added :attr:`~isaaclab.sim.views.BaseFrameView.pose_version`. While it compares equal, the world poses of a frame view
  are unchanged.
* Added :meth:`~isaaclab.renderers.BaseRenderer.update_camera_poses`, which takes the current poses of the cameras that
  moved, and ``SceneDataProvider.cameras_by_data_path``, in which it finds them.
