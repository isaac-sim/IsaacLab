* Deprecated ``get_rendering_dt()`` on ``SimulationContext`` and ``BaseVisualizer``. Use
  ``get_visualization_dt()`` for calls and overrides. Visualizers that use the configured
  interval can omit the hook or return ``None``. The new base method raises ``NotImplementedError``.
