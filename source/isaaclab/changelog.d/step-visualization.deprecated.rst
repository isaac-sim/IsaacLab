* Deprecated ``SimulationContext.render()`` in favor of ``SimulationContext.step_visualization()``.
* Deprecated ``SimulationContext.is_rendering`` in favor of the ``SimulationContext.needs_visualization_step`` property.
* Deprecated ``add_render_callback()`` and ``remove_render_callback()`` in favor of
  ``add_post_visualization_callback()`` and ``remove_post_visualization_callback()``, respectively.
* Deprecated the positional and keyword ``render`` argument to ``SimulationContext.step()``. Use ``visualize=`` instead.
