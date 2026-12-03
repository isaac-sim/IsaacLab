* Added explicit ``dt`` arguments to :meth:`~isaaclab.renderers.BaseRenderer.render` and
  :meth:`~isaaclab.renderers.BaseRenderer.render_batch`. The render context calculates the interval from its
  simulated time and :attr:`~isaaclab.renderers.BaseRenderer.render_time`, shared by renderers on one engine.
  Legacy renderer overrides without ``dt`` continue to work with a deprecation warning; they must accept it
  before the next major release. Temporal renderers should expose their last accepted submission time.
