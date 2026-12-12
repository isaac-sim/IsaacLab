* Fixed zero motion vectors from an OVRTX camera read after another sensor on its engine, such as a lidar, in
  the same physics step. The camera rendered again with no elapsed time. Each step now poses every camera on the
  engine from :attr:`~isaaclab.renderers.camera_render_spec.CameraRenderSpec.pose`, and the camera's first read
  takes the image of the step taken for the other sensor. A read after a scene write, an explicit camera pose or a
  reset still renders again.
