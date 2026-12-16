* Added an optional ``BaseRenderer.flush_transforms()`` hook. ``RenderContext.update_scene_state()`` calls it
  after each renderer updates transforms and geometry, even when no sensor captures a frame.
