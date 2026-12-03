* Added :meth:`~isaaclab.sim.views.BaseFrameView.get_world_transforms`, which returns the world poses of a view
  as one view-owned ``wp.transformf`` array, refreshed in place without allocating.
* Added :meth:`~isaaclab.cloner.path.get_root_worlds` to resolve the environments an environment-root
  expression names, with one error for an expression that names none of the cloned environments.
