* **Breaking:** Registered camera output buffers and metadata destinations during initialization, so
  :meth:`~isaaclab.renderers.BaseRenderer.render` published requested observations without a separate
  readback call. Renderer implementations must accept an ``output_info`` mapping in ``set_outputs`` and
  publish metadata into it during ``render``. Direct callers should register with
  ``renderer.set_outputs(path, buffers, output_info=data.info)`` before rendering. Removed camera data
  arguments from ``RenderContext.render_into_camera`` and ``render_into_cameras``; pass only renderer
  and capture path for each request.
