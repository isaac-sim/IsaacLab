* Added :attr:`~isaaclab.renderers.RenderContext.time` and :meth:`~isaaclab.renderers.BaseRenderer.update_time`.
  :meth:`~isaaclab.renderers.RenderContext.update_scene_state` publishes the simulated time of the physics step to
  every renderer, so renderers with temporal effects step their scene clocks without querying physics. Renderers
  without a scene clock ignore it.
