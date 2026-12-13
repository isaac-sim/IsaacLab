* Added :meth:`~isaaclab.sim.SimulationContext.dispatch_render_callbacks`, which invokes the callbacks of
  :meth:`~isaaclab.sim.SimulationContext.add_render_callback`. A visualizer that draws a frame on demand calls
  it, so the callbacks also run when a headless visualizer records a video.
