* **Breaking:** Changed the root state of :class:`~isaaclab_newton.assets.Articulation` whose base is jointed to the
  world with degrees of freedom, such as a cart's slider, to the base's pose with that joint at zero: joint writes no
  longer move it, it reads zero velocity, and a root pose write no longer depends on the joint positions.
  :attr:`~isaaclab_newton.assets.ArticulationData.projected_gravity_b` and
  :attr:`~isaaclab_newton.assets.ArticulationData.heading_w` still follow the moving base.
