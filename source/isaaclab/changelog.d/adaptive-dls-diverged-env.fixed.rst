* Fixed :class:`~isaaclab.controllers.DifferentialIKController` with ``ik_method="dls"`` or ``"adaptive_dls"``
  raising for the whole batch when one environment's Jacobian grew large enough to swamp the damping in float32.
  That environment now holds its current joint positions.
