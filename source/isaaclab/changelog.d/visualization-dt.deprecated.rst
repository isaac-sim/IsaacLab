* Deprecated ``get_rendering_dt()`` on ``SimulationContext`` and ``BaseVisualizer``. Use
  ``get_visualization_dt()`` for calls and overrides. The base visualizer returns ``None``
  to leave the time step to the simulation context.
