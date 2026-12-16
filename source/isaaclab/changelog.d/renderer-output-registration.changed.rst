* **Breaking:** Registered camera output buffers and metadata destinations during initialization, so
  :meth:`~isaaclab.renderers.BaseRenderer.render` published requested observations without a separate
  readback call. Renderer implementations must accept ``camera_data`` in ``set_outputs`` and publish
  metadata during ``render``. Direct callers should register with
  ``renderer.set_outputs(path, buffers, camera_data=data)`` before rendering. Removed camera data
  arguments from ``RenderContext.render_into_camera`` and ``render_into_cameras``; pass only renderer
  and capture path for each request.
