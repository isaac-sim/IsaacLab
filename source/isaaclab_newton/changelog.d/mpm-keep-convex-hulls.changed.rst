* Changed :class:`~isaaclab_newton.physics.MPMSolver` to keep convex-hull shapes as convex hulls instead of
  retyping every convex hull of the scene as a triangle mesh. The retyping also moved those shapes, such as robot
  links, to the much slower mesh path of Newton's rigid collision detection. Newton's implicit MPM solver accepts
  convex hulls as colliders directly.
