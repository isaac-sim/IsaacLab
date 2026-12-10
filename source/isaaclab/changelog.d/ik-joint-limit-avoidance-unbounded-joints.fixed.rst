* Fixed :class:`~isaaclab.controllers.DifferentialIKController` joint-limit avoidance returning NaN targets for
  every joint when a controlled joint has infinite limits, such as a continuous joint on PhysX; such joints now get
  no direct centering term of their own.
