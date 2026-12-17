* Added ``SimulationContext.step_visualization()`` to advance visualizers and invoke post-visualization callbacks.
* Added ``SimulationContext.needs_visualization_step`` to indicate when visualization should advance periodically.
* Added ``add_post_visualization_callback()`` and ``remove_post_visualization_callback()`` to ``SimulationContext``.
* Added the keyword-only ``visualize`` argument to ``SimulationContext.step()`` to control visualization after physics.
