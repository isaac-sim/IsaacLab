* Fixed :class:`~isaaclab.controllers.DifferentialIKController` with ``ik_method="adaptive_dls"`` raising for the
  whole batch when one environment's Jacobian was large enough to make its damped system singular in float32. That
  environment now holds its joints.
