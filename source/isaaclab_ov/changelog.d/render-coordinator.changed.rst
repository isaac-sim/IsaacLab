* Changed ``OVRTXLidar`` to capture through the render context together with the cameras. An eager scene update
  steps the engine once for the lidars and the cameras of their renderer, where a lidar earlier in the scene stepped
  it first and each camera rendered again. The lidar no longer publishes before its update period expires in an
  eager scene update.
* Changed ``OVRTXRenderer.render`` and ``OVRTXRenderer.render_batch`` to step the engine without copying camera
  images. ``OVRTXRenderer.read_output`` copies the image of a camera into its output buffers, as it already did with
  ``async_rendering``. Code that calls the renderer directly must call ``read_output`` after the render.
