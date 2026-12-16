* Added :meth:`~isaaclab.sim.SimulationContext.add_pre_render_callback`,
  :meth:`~isaaclab.sim.SimulationContext.remove_pre_render_callback` and
  :meth:`~isaaclab.sim.SimulationContext.dispatch_pre_render_callbacks`. The callbacks run before the
  visualizers draw a frame, in :meth:`~isaaclab.sim.SimulationContext.render` and when a visualizer draws a
  frame on demand, so that what they stage is drawn in that same frame.
