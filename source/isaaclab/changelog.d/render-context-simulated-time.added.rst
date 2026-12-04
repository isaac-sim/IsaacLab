* **Breaking:** Added explicit ``dt`` arguments to :meth:`~isaaclab.renderers.BaseRenderer.render` and
  :meth:`~isaaclab.renderers.BaseRenderer.render_batch`. The render context calculates the interval from its
  simulated time and :attr:`~isaaclab.renderers.BaseRenderer.render_time`, shared by renderers on one engine, so a
  later capture at the same simulated time receives exactly zero. Custom renderers must accept ``dt``; temporal
  renderers must expose their last accepted submission time. Direct calls default to zero time; callers advancing
  an engine must supply the elapsed interval.
