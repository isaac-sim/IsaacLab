* **Breaking:** Renamed the time step hook on ``SimulationContext`` and ``BaseVisualizer`` to
  ``get_visualization_dt()``. Rename any ``get_rendering_dt()`` overrides and corresponding
  ``super()`` calls so visualization steps use the custom time step.
