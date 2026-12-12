* Added :meth:`~isaaclab.renderers.base_renderer.BaseRenderer.reset_mask`, which :class:`~isaaclab.sensors.Camera`
  calls on every reset with the mask of its reset environments. Its default calls
  :meth:`~isaaclab.renderers.base_renderer.BaseRenderer.reset`, so a renderer that implements only that method keeps
  working, and a renderer can override it to reset only the environments of a reset given by a mask.
