* **Breaking:** Registered camera output buffers and metadata destinations during initialization.
  Renderers must accept ``output_info`` in ``set_outputs`` and allow ``read_output(path)`` without a
  camera data argument. Direct callers should register with
  ``renderer.set_outputs(path, buffers, output_info=info)`` and call ``renderer.read_output(path)``
  before reading the buffers. Removed camera data arguments from
  ``RenderContext.render_into_camera`` and ``render_into_cameras``. Pass only the renderer and capture
  path for each request.
