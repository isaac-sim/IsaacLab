* Added :meth:`~isaaclab.renderers.render_context.RenderContext.advance` and
  :meth:`~isaaclab.renderers.base_renderer.BaseRenderer.advance`. :class:`~isaaclab.sim.SimulationContext` calls
  them after each physics step, including replayed steps, so a renderer whose sensors share one clock learns the
  simulated time of its next capture without rendering. The default does nothing.
