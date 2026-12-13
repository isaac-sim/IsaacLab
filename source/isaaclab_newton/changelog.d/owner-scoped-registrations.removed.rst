* **Breaking:** Removed the ``__del__`` method of :class:`~isaaclab_newton.sim.views.NewtonSiteFrameView`, which only
  ended the model-ready registration that now ends with the view.
  :meth:`~isaaclab_newton.sim.views.NewtonSiteFrameView.close` still ends it early.
