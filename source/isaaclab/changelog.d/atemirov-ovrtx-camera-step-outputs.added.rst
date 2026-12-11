* Added :attr:`~isaaclab.renderers.camera_render_spec.CameraRenderSpec.pose`, the world poses of a camera's next
  capture. A renderer that renders several sensors in one step reads them before the step, so a step taken for
  another sensor renders the camera at the pose of its own capture.
