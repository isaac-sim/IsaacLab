* **Breaking:** Registered camera output buffers and metadata destinations during initialization.
  Renderers must accept ``output_info`` in ``set_outputs`` and can implement ``wait_for_output(path)``
  to complete each observation on first use. Direct callers should register with
  ``renderer.set_outputs(path, buffers, output_info=info)`` and call ``renderer.wait_for_output(path)``
  before reading the buffers. Removed camera data arguments from
  ``RenderContext.render_into_camera`` and ``render_into_cameras``. Pass only the renderer and capture
  path for each request.
