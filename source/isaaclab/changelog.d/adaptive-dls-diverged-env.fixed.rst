* Fixed :class:`~isaaclab.controllers.DifferentialIKController` with ``ik_method="adaptive_dls"`` raising for the
  whole batch when one environment's state diverged. The diverged environment now gets an unusable step of its own.
