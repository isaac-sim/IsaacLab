* Changed the eager camera batch update to :meth:`~isaaclab.renderers.RenderContext.capture_sensors`, which
  captures rendered sensors of any type together, such as cameras and the OVRTX lidar. Every sensor writes its
  pose before the context steps a renderer, so one step serves that renderer's sensors.
